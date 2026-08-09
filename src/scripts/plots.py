import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def style_figure(fig):
    fig.update_layout(
        width=1000,
        height=700,
        xaxis_title="q (Å⁻¹)",
        yaxis_title="Intensity (a.u.)",
        font=dict(
            family="Times New Roman",
            size=16
        ),
        xaxis_title_font=dict(size=20),
        yaxis_title_font=dict(size=20),
        margin=dict(
            l=70,
            r=20,
            t=20,
            b=70
        ),
        legend=dict(
            font=dict(size=16),
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top"
        )
    )

    fig.update_xaxes(
        tickfont=dict(size=20),
        showgrid=True,
        zeroline=True
    )

    fig.update_yaxes(
        tickfont=dict(size=20),
        showgrid=False,
        zeroline=False
    )

    return fig


def make_plot(label, q, measured, denoised, uncertainty, background, output_folder):
    y_max = np.max(measured)
    offset = -0.10 * y_max

    residual = (measured - background) - denoised
    residual_shifted = residual + offset

    fig = go.Figure()

    # Measured data
    fig.add_trace(go.Scatter(
        x=q,
        y=measured,
        mode="lines",
        name="Measured",
        line=dict(color="blue", width=1.6)
    ))

    # Peak posterior mean 
    fig.add_trace(go.Scatter(
        x=q,
        y=denoised,
        mode="lines",
        name="Peak posterior mean",
        line=dict(color="darkorange", width=1.5)
    ))

    # Reconstruction posterior uncertainty
    fig.add_trace(go.Scatter(
        x=np.concatenate([q, q[::-1]]),
        y=np.concatenate([
            denoised + uncertainty,
            (denoised - uncertainty)[::-1]
        ]),
        fill="toself",
        fillcolor="rgba(100,100,100,0.25)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="Reconstruction uncertainty"
    ))

    # Background posterior mean
    fig.add_trace(go.Scatter(
        x=q,
        y=background,
        mode="lines",
        name="Background posterior mean",
        line=dict(color="red", width=1.6, dash="dash")
    ))

    # Residual 
    fig.add_trace(go.Scatter(
        x=q,
        y=residual_shifted,
        mode="lines",
        name="Residual",
        line=dict(color="lime", width=1.2)
    ))

    # # Residual baseline
    # fig.add_hline(
    #     y=offset,
    #     line_dash="dash",
    #     line_color="gray",
    #     line_width=1
    # )

    style_figure(fig)

    output_name = output_folder / f"{label}_final.pdf" # saves to output folder. TB uploaded to Overleaf after Building. 
    fig.write_image(output_name)
    fig.show() 

    return fig



def make_background_comparison_figure(datasets, output_folder):
    measured_color = "black"
    nifty_color = "#E64B35"
    gsas_color = "#00A087"
    nifty_uncertainty_color = "rgba(230,75,53,0.20)"

    fig = make_subplots(
    rows=4,
    cols=2,
    specs=[
        [{}, {}],
        [{}, {}],
        [{}, {}],
        [{"colspan": 2}, None],
    ],
    subplot_titles=["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"],
    horizontal_spacing=0.08,
    vertical_spacing=0.11,
)

    positions = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1)]

    for i, (d, (r, c)) in enumerate(zip(datasets, positions)):
        showlegend = i == 0

        x = d["x"]
        y = d["measured"]
        bn = d["nifty_background"]
        bu = d["nifty_uncertainty"]
        bg = d["gsas_background"]

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name="Measured",
                mode="lines",
                line=dict(color=measured_color, width=1),
                showlegend=showlegend,
            ),
            row=r,
            col=c,
        )

        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x, x[::-1]]),
                y=np.concatenate([
                    bn + bu,
                    (bn - bu)[::-1],
                ]),
                fill="toself",
                fillcolor=nifty_uncertainty_color,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="NIFTy posterior uncertainty",
                showlegend=showlegend,
            ),
            row=r,
            col=c,
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=bn,
                name="NIFTy",
                mode="lines",
                line=dict(color=nifty_color, width=2),
                showlegend=showlegend,
            ),
            row=r,
            col=c,
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=bg,
                name="GSAS-II",
                mode="lines",
                line=dict(color=gsas_color, width=2),
                showlegend=showlegend,
            ),
            row=r,
            col=c,
        )
    
        
    fig.update_layout(
    width=800,
    height=900,
    font=dict(family="Times New Roman", size=14),
    margin=dict(l=90, r=300, t=60, b=90),
    legend=dict(
        font=dict(size=14),
        x=1.02,
        y=0.68,
        xanchor="left",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.8)"
    )
)

    fig.update_xaxes(title_text=None, tickfont=dict(size=14))
    fig.update_yaxes(title_text=None, tickfont=dict(size=14))

    fig.update_yaxes(title_text="Intensity (a.u.)", row=2, col=1, title_font=dict(size=18), tickfont=dict(size=14), showgrid=True, zeroline=False)

    fig.update_xaxes(title_text="q (Å⁻¹)", row=4, col=1, title_font=dict(size=18), tickfont=dict(size=14), showgrid=True, zeroline=False)


    output_path = output_folder / "nifty_gsas_background_comparison.pdf"
    fig.write_image(output_path)

    return fig
