import numpy as np
import plotly.graph_objects as go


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