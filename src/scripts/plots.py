import os
import sys
import warnings
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from matplotlib import pyplot as plt

# Distinct colours and line styles also help when printing in greyscale.
OBSERVED = "#444444"
NIFTY = "#0072B2"
BACKGROUND = "#D55E00"
RESIDUAL = "#009E73"


def style_figure(fig):
    fig.update_layout(template="simple_white", width=1100, height=900, font=dict(family="Times New Roman", size=16), margin=dict(l=90, r=30, t=160, b=65), legend=dict(font=dict(size=14), orientation="h", x=0, y=1.08, xanchor="left", yanchor="bottom"))
    fig.update_xaxes(title_font=dict(size=18), tickfont=dict(size=14), showline=True, ticks="inside", showgrid=False)
    fig.update_yaxes(title_text="Intensity (arb. units)", title_font=dict(size=18), tickfont=dict(size=14), showline=True, ticks="inside", showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig


def make_plot(label, q, measured, denoised, uncertainty, background, output_folder, background_uncertainty=None, total_uncertainty=None):
    #Denoised are  peaks only;
    q, measured, denoised, background = [np.asarray(v, dtype=float) for v in (q, measured, denoised, background)]
    if any(v.ndim != 1 or v.shape != q.shape or not np.all(np.isfinite(v)) for v in (q, measured, denoised, background)):
        raise ValueError("Plot vectors must be finite, matching 1D arrays.")
    if np.any(np.diff(q) <= 0):
        raise ValueError("Q must be increasing.")
    for error in (uncertainty, background_uncertainty, total_uncertainty):
        if error is not None and (np.shape(error) != q.shape or np.any(np.asarray(error) < 0) or not np.all(np.isfinite(error))):
            raise ValueError("Uncertainties must be finite, nonnegative and match Q.")
    total = denoised + background
    residual = measured - total
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.4, 0.4, 0.2], subplot_titles=["(a) Full diffraction pattern", "(b) Background-corrected pattern", "(c) Residual"])

    # Full pattern: total signal and background, each with its own available s.u.
    if total_uncertainty is not None:
        fig.add_trace(go.Scatter(x=np.concatenate([q, q[::-1]]), y=np.concatenate([total + total_uncertainty, (total - total_uncertainty)[::-1]]), fill="toself", fillcolor="rgba(0,114,178,0.18)", line=dict(width=0), hoverinfo="skip", name="Total mean ± 1 s.u."), row=1, col=1)
    if background_uncertainty is not None:
        fig.add_trace(go.Scatter(x=np.concatenate([q, q[::-1]]), y=np.concatenate([background + background_uncertainty, (background - background_uncertainty)[::-1]]), fill="toself", fillcolor="rgba(213,94,0,0.25)", line=dict(width=0), hoverinfo="skip", name="Background mean ± 1 s.u."), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=measured, mode="markers", name="Observed", marker=dict(color=OBSERVED, size=3, opacity=0.65)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=total, mode="lines", name="Total posterior mean", line=dict(color=NIFTY, width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=background, mode="lines", name="Background posterior mean", line=dict(color=BACKGROUND, width=1.6, dash="dash")), row=1, col=1)
    if background_uncertainty is None:
        fig.add_annotation(text="Background s.u. not supplied", x=0.01, y=0.95, xref="x domain", yref="y domain", showarrow=False, xanchor="left", font=dict(size=12))

    # Peak-only comparison
    if uncertainty is not None:
        fig.add_trace(go.Scatter(x=np.concatenate([q, q[::-1]]), y=np.concatenate([denoised + uncertainty, (denoised - uncertainty)[::-1]]), fill="toself", fillcolor="rgba(0,114,178,0.20)", line=dict(width=0), hoverinfo="skip", name="Peak mean ± 1 s.u."), row=2, col=1)
    else:
        fig.add_annotation(text="Peak s.u. unavailable", x=0.01, y=0.95, xref="x2 domain", yref="y2 domain", showarrow=False, xanchor="left", font=dict(size=12))
    fig.add_trace(go.Scatter(x=q, y=measured - background, mode="markers", name="Background-corrected observations", marker=dict(color=OBSERVED, size=3, opacity=0.65)), row=2, col=1)
    fig.add_trace(go.Scatter(x=q, y=denoised, mode="lines", name="Peak posterior mean", line=dict(color=NIFTY, width=1.6)), row=2, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.7, row=2, col=1)

    
    fig.add_trace(go.Scatter(x=q, y=residual, mode="lines", name="Observed − total posterior mean", line=dict(color=RESIDUAL, width=1)), row=3, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.8, row=3, col=1)
    style_figure(fig)
    fig.update_layout(title=dict(text=label, x=0.5, y=0.99))
    fig.update_xaxes(title_text="Q (Å⁻¹)", row=3, col=1)
    fig.update_yaxes(title_text="Residual (arb. units)", row=3, col=1)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_folder / f"{label}_final.html", include_plotlyjs=True)
    fig.write_image(output_folder / f"{label}_final.pdf")
    return fig


def make_background_comparison_figure(datasets, output_folder):
    if len(datasets) != 7:
        raise ValueError("The background comparison layout requires seven datasets.")
    fig = make_subplots(rows=4, cols=2, specs=[[{}, {}], [{}, {}], [{}, {}], [{"colspan": 2}, None]], subplot_titles=["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"], horizontal_spacing=0.12, vertical_spacing=0.12)
    positions = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1)]
    for i, (d, (r, c)) in enumerate(zip(datasets, positions)):
        showlegend = i == 0
        x = np.asarray(d["x"])
        y, bn, bu, bg = [np.asarray(d[key]) for key in ("measured", "nifty_background", "nifty_uncertainty", "gsas_background")]
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([bn + bu, (bn - bu)[::-1]]), fill="toself", fillcolor="rgba(0,114,178,0.20)", line=dict(width=0), hoverinfo="skip", name="NIFTy background ± 1 s.u.", showlegend=showlegend), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=y, name="Observed", mode="lines", line=dict(color=OBSERVED, width=1), showlegend=showlegend), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=bn, name="NIFTy", mode="lines", line=dict(color=NIFTY, width=1.6), showlegend=showlegend), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=bg, name="GSAS-II", mode="lines", line=dict(color=BACKGROUND, width=1.6, dash="dash"), showlegend=showlegend), row=r, col=c)
    fig.update_layout(template="simple_white", width=1100, height=1200, font=dict(family="Times New Roman", size=14), margin=dict(l=90, r=40, t=100, b=70), legend=dict(orientation="h", x=0, y=1.07, font=dict(size=14)))
    # This preserves the existing assumption that each dataset's x is already Q.
    fig.update_xaxes(title_text="Q (Å⁻¹)", tickfont=dict(size=12), showgrid=False)
    fig.update_yaxes(title_text="Intensity (arb. units)", tickfont=dict(size=12), showgrid=True, gridcolor="#eeeeee", zeroline=False)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_image(output_folder / "nifty_gsas_background_comparison.pdf")
    return fig


def subplots(fit_params_measured, fit_params_fitted, peaks_to_show, gaussian):
    fig, ax = plt.subplots(2 * len(peaks_to_show), 2, figsize=(11, 5.5 * len(peaks_to_show)), squeeze=False)
    for i, peak_no in enumerate(peaks_to_show):
        measured = next((d for d in fit_params_measured if d["peak_number"] == peak_no), None)
        fitted = next((d for d in fit_params_fitted if d["peak_number"] == peak_no), None)
        if measured is None or fitted is None:
            raise ValueError(f"Peak {peak_no} is missing from one of the fitted datasets.")
        for col, (data, title) in enumerate([(measured, "Observed"), (fitted, "Reconstructed")]):
            top, bottom = ax[2 * i, col], ax[2 * i + 1, col]
            fit_label = "Gaussian fit" if gaussian else "Voigt fit"
            top.plot(data["x"], data["fit"], lw=1.5, color=NIFTY, label=fit_label)
            top.axhline(data["popt"][-1], ls="--", lw=1, color=BACKGROUND, label="Fitted baseline")
            top.errorbar(data["x"], data["y"], yerr=data["sigma"], fmt=".", ms=4, color=OBSERVED, label=title)
            if col == 1 and data["sigma"] is not None:
                top.fill_between(data["x"], data["y"] - data["sigma"], data["y"] + data["sigma"], color=NIFTY, alpha=0.2, label="± 1 s.u.")
            top.set(xlabel="Q (Å⁻¹)", ylabel="Intensity (arb. units)")
            top.text(0.02, 0.95, f"({chr(97 + 4 * i + col)})", transform=top.transAxes, va="top", fontsize=12)
            top.legend(fontsize=10, loc="upper right")
            bottom.axhline(0, ls="--", lw=0.7, color="gray")
            bottom.plot(data["x"], data["y"] - data["fit"], ".-", ms=3, color=RESIDUAL)
            bottom.set(xlabel="Q (Å⁻¹)", ylabel="Residual (arb. units)")
            bottom.text(0.02, 0.95, f"({chr(99 + 4 * i + col)})", transform=bottom.transAxes, va="top", fontsize=12)
            for panel in (top, bottom):
                panel.xaxis.label.set_size(14)
                panel.yaxis.label.set_size(14)
                panel.tick_params(labelsize=11)
    fig.tight_layout()
    return fig


def show_analysis_outputs(area_table, full_figure=None, peak_figure=None):
    default = "0" if os.environ.get("CI", "").lower() in ("true", "1") else "1"
    if os.environ.get("SHOW_ANALYSIS_PLOTS", default) != "1":
        if peak_figure is not None:
            plt.close(peak_figure)
        return
    if full_figure is not None:
        full_figure.show()
    table_image = plt.imread(area_table.attrs["table_image"])
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.imshow(table_image)
    ax.axis("off")
    fig.tight_layout()
    backend = plt.get_backend().lower()
    if backend in ("agg", "pdf", "svg", "ps", "pgf", "cairo", "template") or "inline" in backend:
        warnings.warn("Matplotlib is not using a desktop backend; inspect the saved table and peak figure files, or select an interactive backend.")
    plt.show(block=True)
    
    if sys.stdin.isatty():
        input("Review the full pattern, selected peaks and table; press Enter to continue: ")
    else:
        warnings.warn("No interactive terminal: cannot wait for confirmation of the Plotly review.")
    plt.close(fig)
    if peak_figure is not None:
        plt.close(peak_figure)
