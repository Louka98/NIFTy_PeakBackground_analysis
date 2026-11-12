import os
import sys
import warnings
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from matplotlib import pyplot as plt

# I use the same colors in all figures so they look consistent.
# The different line styles helps me see the background curves easier.
OBSERVED = "#444444"
NIFTY = "#0072B2"
BACKGROUND = "#D55E00"
RESIDUAL = "#009E73"
TOTAL = "#7B3294"
GSAS = "#7B3294"



def pattern_title(label):
    return {
        "sa": "Standard silicon",
        "s": "Silicon with added complex background",
        "mcstas": "Simulated silicon (McStas)",
    }.get(label, label)



def check_gsas_background(background):
    background = np.asarray(background, dtype=float)
    if not np.all(np.isfinite(background)):
        raise ValueError("GSAS-II background contains nonfinite values.")
    if np.all(background == 0):
        raise ValueError("GSAS-II y_bkg is entirely zero. Check the exported background before comparing areas; do not substitute y_obs or y_calc automatically.")



def style_figure(fig):
    fig.update_layout(
        template="simple_white",
        width=1350,
        height=900,
        font=dict(family="Times New Roman", size=16),
        margin=dict(l=90, r=330, t=80, b=65),
        legend=dict(font=dict(size=14), orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    )
    fig.update_xaxes(title_font=dict(size=18), tickfont=dict(size=14), showline=True, ticks="inside", showgrid=False)
    fig.update_yaxes(title_text="Intensity (arb. units)", title_font=dict(size=18), tickfont=dict(size=14), showline=True, ticks="inside", showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig



def make_plot(label, q, measured, denoised, uncertainty, background, output_folder, background_uncertainty=None, total_uncertainty=None, peak_annotations=None):
    # Here I plot only NIFTy results with the observations, there is no GSAS curve.
    # I show the posterior mean, uncertainty and residual to check the reconstruction.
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

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.4, 0.4, 0.2],
        subplot_titles=["(a) Full diffraction pattern", "(b) Background-corrected pattern", "(c) Residual"],
    )

    if total_uncertainty is not None:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([q, q[::-1]]),
                y=np.concatenate([total + total_uncertainty, (total - total_uncertainty)[::-1]]),
                fill="toself",
                fillcolor="rgba(123,50,148,0.18)",
                line=dict(width=0),
                hoverinfo="skip",
                name="Total mean ± 1 s.u.",
            ),
            row=1,
            col=1,
        )
    if background_uncertainty is not None:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([q, q[::-1]]),
                y=np.concatenate([background + background_uncertainty, (background - background_uncertainty)[::-1]]),
                fill="toself",
                fillcolor="rgba(213,94,0,0.25)",
                line=dict(width=0),
                hoverinfo="skip",
                name="Background mean ± 1 s.u.",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(go.Scatter(x=q, y=measured, mode="markers", name="Observed", marker=dict(color=OBSERVED, size=3, opacity=0.65)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=total, mode="lines", name="Total posterior mean", line=dict(color=TOTAL, width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=background, mode="lines", name="Background posterior mean", line=dict(color=BACKGROUND, width=1.6, dash="dash")), row=1, col=1)

    if background_uncertainty is None:
        fig.add_annotation(text="Background s.u. not supplied", x=0.01, y=0.95, xref="x domain", yref="y domain", showarrow=False, xanchor="left", font=dict(size=12))

    if uncertainty is not None:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([q, q[::-1]]),
                y=np.concatenate([denoised + uncertainty, (denoised - uncertainty)[::-1]]),
                fill="toself",
                fillcolor="rgba(0,114,178,0.20)",
                line=dict(width=0),
                hoverinfo="skip",
                name="Peak mean ± 1 s.u.",
            ),
            row=2,
            col=1,
        )
    else:
        fig.add_annotation(text="Peak s.u. unavailable", x=0.01, y=0.95, xref="x2 domain", yref="y2 domain", showarrow=False, xanchor="left", font=dict(size=12))

    fig.add_trace(go.Scatter(x=q, y=measured - background, mode="markers", name="Background-corrected observations", marker=dict(color=OBSERVED, size=3, opacity=0.65, symbol="circle-open")), row=2, col=1)
    fig.add_trace(go.Scatter(x=q, y=denoised, mode="lines", name="Peak posterior mean", line=dict(color=NIFTY, width=1.6)), row=2, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.7, row=2, col=1)

    fig.add_trace(go.Scatter(x=q, y=residual, mode="lines", name="Residual (observed − total)", line=dict(color=RESIDUAL, width=1)), row=3, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.8, row=3, col=1)

    # I label only the selected peaks on the full pattern, the others are in the table.
    for center, hkl in (peak_annotations or []):
        index = int(np.argmin(np.abs(q - center)))
        short_label = hkl if len(hkl) <= 55 else hkl[:52] + "..."
        fig.add_annotation(x=float(q[index]), y=float(measured[index]), text=short_label,
                           showarrow=True, arrowhead=2, ax=0, ay=-30,
                           font=dict(size=10), row=1, col=1)

    style_figure(fig)
    # Each subplot gets its own legend. The residual stays beside the last panel.
    for trace in fig.data:
        if trace.yaxis == "y":
            trace.legend = "legend"
        elif trace.yaxis == "y2":
            trace.legend = "legend2"
        elif trace.yaxis == "y3":
            trace.legend = "legend3"
    fig.update_layout(
        margin=dict(l=90, r=285, t=80, b=65),
        legend=dict(x=1.01, y=1.0, xanchor="left", yanchor="top", font=dict(size=12)),
        legend2=dict(x=1.01, y=0.54, xanchor="left", yanchor="top", font=dict(size=12)),
        legend3=dict(x=1.01, y=0.12, xanchor="left", yanchor="top", font=dict(size=12)),
    )
    #fig.update_layout(title=dict(text=pattern_title(label), x=0.5, y=0.99))
    fig.update_xaxes(title_text="Q (Å⁻¹)", row=3, col=1)
    fig.update_yaxes(title_text="Residual (arb. units)", row=3, col=1)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_folder / f"{label}_final.html", include_plotlyjs=True)
    fig.write_image(output_folder / f"{label}_final.pdf")
    return fig



def make_gsas_comparison_plot(case, output_folder):
    # I always use Q on the x axis, the original GSAS 2theta was only for reading.
    q = np.asarray(case["q"], dtype=float)
    measured = np.asarray(case["measured"])
    nifty = np.asarray(case["background"])
    gsas = np.asarray(case["gsas_background"])
    check_gsas_background(gsas)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=["(a) Background estimates", "(b) Background-subtracted observations"])
    fig.add_trace(go.Scatter(x=q, y=measured, mode="lines", name="Observed", line=dict(color=OBSERVED, width=1)), row=1, col=1)
    for background, colour, dash, name in [(nifty, BACKGROUND, "dash", "NIFTy"), (gsas, GSAS, "dot", "GSAS-II")]:
        fig.add_trace(go.Scatter(x=q, y=background, mode="lines", name=f"{name} background", line=dict(color=colour, width=2, dash=dash)), row=1, col=1)
        fig.add_trace(go.Scatter(x=q, y=measured - background, mode="lines", name=f"Observed − {name} background", line=dict(color=colour, width=1.2, dash=dash)), row=2, col=1)

    error = case.get("background_uncertainty")
    if error is not None:
        error = np.asarray(error)
        if error.shape != q.shape or np.any(error < 0) or not np.all(np.isfinite(error)):
            raise ValueError("Background uncertainty must be finite, nonnegative and match Q.")
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([q, q[::-1]]),
                y=np.concatenate([nifty + error, (nifty - error)[::-1]]),
                fill="toself",
                fillcolor="rgba(213,94,0,0.18)",
                line=dict(width=0),
                name="NIFTy background ± 1 s.u.",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0, line_color="gray", line_width=0.7, row=2, col=1)
    style_figure(fig)
    fig.update_layout(height=750, title=dict(text=pattern_title(case["label"]), x=0.5))
    fig.update_xaxes(title_text="Q (Å⁻¹)", row=2, col=1)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_image(output_folder / f"{case['label']}_final.pdf")
    fig.write_html(output_folder / f"{case['label']}_final.html", include_plotlyjs=True)
    return fig



def make_background_comparison_figure(datasets, output_folder):
    if not datasets:
        raise ValueError("No background comparison datasets supplied.")
    rows = (len(datasets) + 1) // 2
    specs = [[{}, {}] for _ in range(rows)]
    if len(datasets) % 2:
        specs[-1] = [{"colspan": 2}, None]
    titles = [f"({chr(97 + i)}) {pattern_title(d['label'])}" for i, d in enumerate(datasets)]
    fig = make_subplots(rows=rows, cols=2, specs=specs, subplot_titles=titles, horizontal_spacing=0.12, vertical_spacing=min(0.12, 0.4 / rows))
    band_legend_shown = False
    for i, d in enumerate(datasets):
        r, c = i // 2 + 1, i % 2 + 1
        x = np.asarray(d["q"])
        y, bn, bg = [np.asarray(d[key]) for key in ("measured", "background", "gsas_background")]
        check_gsas_background(bg)
        bu = d.get("background_uncertainty")
        if bu is not None:
            bu = np.asarray(bu)
            if bu.shape != x.shape or np.any(bu < 0) or not np.all(np.isfinite(bu)):
                raise ValueError("Background uncertainty must match the comparison grid.")
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([x, x[::-1]]),
                    y=np.concatenate([bn + bu, (bn - bu)[::-1]]),
                    fill="toself",
                    fillcolor="rgba(213,94,0,0.20)",
                    line=dict(width=0),
                    hoverinfo="skip",
                    name="NIFTy background ± 1 s.u.",
                    showlegend=not band_legend_shown,
                ),
                row=r,
                col=c,
            )
            band_legend_shown = True
        fig.add_trace(go.Scatter(x=x, y=y, name="Observed", mode="lines", line=dict(color=OBSERVED, width=1), showlegend=i == 0), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=bn, name="NIFTy background", mode="lines", line=dict(color=BACKGROUND, width=1.6, dash="dash"), showlegend=i == 0), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=bg, name="GSAS-II background", mode="lines", line=dict(color=GSAS, width=1.6, dash="dot"), showlegend=i == 0), row=r, col=c)

    fig.update_layout(
        template="simple_white",
        width=1100,
        height=350 * rows,
        font=dict(family="Times New Roman", size=14),
        margin=dict(l=90, r=40, t=100, b=70),
        legend=dict(orientation="h", x=0, y=1.07, font=dict(size=14)),
    )
    fig.update_xaxes(title_text="Q (Å⁻¹)", tickfont=dict(size=12), showgrid=False)
    fig.update_yaxes(title_text="Intensity (arb. units)", tickfont=dict(size=12), showgrid=True, gridcolor="#eeeeee", zeroline=False)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_image(output_folder / "nifty_gsas_background_comparison.pdf")
    fig.write_html(output_folder / "nifty_gsas_background_comparison.html", include_plotlyjs=True)

    # I keep the saved PDF/HTML and dont open a new browser for every figure.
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
    # I dont show or stop for any plot, the files was already saved before.
    # This old helper stays here in case an other script still imports it.
    if peak_figure is not None:
        plt.close(peak_figure)
