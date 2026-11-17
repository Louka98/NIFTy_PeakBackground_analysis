import os
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from matplotlib import pyplot as plt


# Same colours in all plots.
OBSERVED = "#444444"
NIFTY = "#0072B2"
BACKGROUND = "#D55E00"
RESIDUAL = "#009E73"
TOTAL = "#7B3294"
GSAS = "#7B3294"


def style_figure(fig):
    fig.update_layout(
        template="simple_white", width=900, height=820,
        font=dict(family="Times New Roman", size=18),
        margin=dict(l=85, r=235, t=75, b=65),
        legend=dict(font=dict(size=16), x=1.02, y=1),
    )
    fig.update_xaxes(title_font=dict(size=19), tickfont=dict(size=16),
                     showline=True, ticks="inside", showgrid=False)
    fig.update_yaxes(title_text="Intensity (arb. units)", title_font=dict(size=19),
                     tickfont=dict(size=16), showline=True, ticks="inside",
                     showgrid=True, gridcolor="#eeeeee", zeroline=False)
    return fig


def make_plot(label, q, measured, denoised, uncertainty, background, output_folder,
              background_uncertainty=None, total_uncertainty=None, gsas_background=None):
    q = np.asarray(q)
    measured = np.asarray(measured)
    denoised = np.asarray(denoised)
    background = np.asarray(background)
    total = denoised + background
    residual = measured - total

    # The full pattern, peaks and residual are in seperate panels.
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09,
        row_heights=[0.4, 0.4, 0.2],
        subplot_titles=["(a) Full diffraction pattern", "(b) Background-corrected pattern", "(c) Residual"],
    )

    if total_uncertainty is not None:
        fig.add_trace(go.Scatter(
            x=np.r_[q, q[::-1]],
            y=np.r_[total + total_uncertainty, (total - total_uncertainty)[::-1]],
            fill="toself", fillcolor="rgba(123,50,148,0.18)",
            line=dict(width=0), hoverinfo="skip", name="Total mean ± 1 s.u."), row=1, col=1)

    if background_uncertainty is not None:
        fig.add_trace(go.Scatter(
            x=np.r_[q, q[::-1]],
            y=np.r_[background + background_uncertainty, (background - background_uncertainty)[::-1]],
            fill="toself", fillcolor="rgba(213,94,0,0.25)",
            line=dict(width=0), hoverinfo="skip", name="Background mean ± 1 s.u."), row=1, col=1)

    fig.add_trace(go.Scatter(x=q, y=measured, mode="markers", name="Observed",
                             marker=dict(color=OBSERVED, size=3, opacity=0.65)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=total, mode="lines", name="Total posterior mean",
                             line=dict(color=TOTAL, width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=q, y=background, mode="lines", name="Background posterior mean",
                             line=dict(color=BACKGROUND, width=1.6, dash="dash")), row=1, col=1)

    # Background is subtracted from the observations here.
    if uncertainty is not None:
        fig.add_trace(go.Scatter(
            x=np.r_[q, q[::-1]],
            y=np.r_[denoised + uncertainty, (denoised - uncertainty)[::-1]],
            fill="toself", fillcolor="rgba(0,114,178,0.20)",
            line=dict(width=0), hoverinfo="skip", name="Peak mean ± 1 s.u."), row=2, col=1)

    fig.add_trace(go.Scatter(x=q, y=measured - background, mode="markers",
                             name="Background-corrected observations",
                             marker=dict(color=OBSERVED, size=3, opacity=0.65, symbol="circle-open")), row=2, col=1)
    fig.add_trace(go.Scatter(x=q, y=denoised, mode="lines", name="Peak posterior mean",
                             line=dict(color=NIFTY, width=1.6)), row=2, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.7, row=2, col=1)

    fig.add_trace(go.Scatter(x=q, y=residual, mode="lines", name="Residual (observed − total)",
                             line=dict(color=RESIDUAL, width=1)), row=3, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.8, row=3, col=1)

    style_figure(fig)
    fig.update_xaxes(title_text="Q (Å⁻¹)", row=3, col=1)
    fig.update_yaxes(title_text="Residual (arb. units)", row=3, col=1)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_folder / f"{label}_final.html", include_plotlyjs=True)
    fig.write_image(output_folder / f"{label}_final.pdf")
    return fig


def make_gsas_comparison_plot(case, output_folder):
    # GSAS and NIFTy in two seperate figures, no panel letters.
    q = np.asarray(case["q"])
    measured = np.asarray(case["measured"])
    nifty = np.asarray(case["background"])
    gsas = np.asarray(case["gsas_background"])
    if np.all(gsas == 0):
        raise ValueError("GSAS background is all zero. Check the input file.")

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    fig_bg = go.Figure()
    error = case.get("background_uncertainty")
    if error is not None:
        fig_bg.add_trace(go.Scatter(
            x=np.r_[q, q[::-1]],
            y=np.r_[nifty + error, (nifty - error)[::-1]],
            fill="toself", fillcolor="rgba(213,94,0,0.18)",
            line=dict(width=0), hoverinfo="skip", name="NIFTy background ± 1 s.u."))

    fig_bg.add_trace(go.Scatter(x=q, y=measured, mode="lines", name="Observed",
                                line=dict(color=OBSERVED, width=1)))
    fig_bg.add_trace(go.Scatter(x=q, y=nifty, mode="lines", name="NIFTy background",
                                line=dict(color=BACKGROUND, width=2, dash="dash")))
    fig_bg.add_trace(go.Scatter(x=q, y=gsas, mode="lines", name="GSAS-II background",
                                line=dict(color=GSAS, width=2, dash="dot")))

    fig_corrected = go.Figure()
    fig_corrected.add_trace(go.Scatter(x=q, y=measured - nifty, mode="lines",
                                       name="Observed − NIFTy background",
                                       line=dict(color=BACKGROUND, width=1.4)))
    fig_corrected.add_trace(go.Scatter(x=q, y=measured - gsas, mode="lines",
                                       name="Observed − GSAS-II background",
                                       line=dict(color=GSAS, width=1.4, dash="dot")))
    fig_corrected.add_hline(y=0, line_color="gray", line_width=0.8)

    # Each GSAS comparison is on its own, titles are added in Overleaf.
    for fig in (fig_bg, fig_corrected):
        fig.update_layout(
            template="simple_white", width=800, height=455,
            font=dict(family="Times New Roman", size=18),
            margin=dict(l=90, r=40, t=90, b=70),
            legend=dict(orientation="h", x=0, y=1.13, font=dict(size=16)),
            title=None,
        )
        fig.update_xaxes(title_text="Q (Å⁻¹)", title_font=dict(size=19),
                         tickfont=dict(size=15), showline=True, showgrid=False)
        fig.update_yaxes(title_text="Intensity (arb. units)", title_font=dict(size=19),
                         tickfont=dict(size=15), showline=True, showgrid=True,
                         gridcolor="#eeeeee", zeroline=False)

    fig_bg.write_html(output_folder / f"{case['label']}_final.html", include_plotlyjs=True)
    fig_corrected.write_html(output_folder / f"{case['label']}_corrected.html", include_plotlyjs=True)
    fig_bg.write_image(output_folder / f"{case['label']}_final.pdf")
    fig_corrected.write_image(output_folder / f"{case['label']}_corrected.pdf")
    return fig_bg, fig_corrected


def show_analysis_outputs(area_table, full_figure=None, peak_figure=None): #just in case i wanna see the figs
    if os.environ.get("SHOW_ANALYSIS_PLOTS", "0") == "1":
        if full_figure is not None:
            full_figure.show()
        image = plt.imread(area_table.attrs["table_image"])
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.imshow(image)
        ax.axis("off")
        plt.show(block=False)
        plt.close(fig)

    if peak_figure is not None:
        plt.close(peak_figure)
