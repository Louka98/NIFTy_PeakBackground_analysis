from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import paths


# Input and output folders
data_folder = paths.data / "neutron_results"
output_folder = paths.figures / "neutron"
output_folder.mkdir(parents=True, exist_ok=True)


def read_data(filename):
    """Read one .dat file from the neutron_results folder."""
    return np.loadtxt(data_folder / filename)


def make_neutron_plot(label, q, measured, denoised, uncertainty, background):
    """Create and save one neutron diffraction figure."""

    # Residual shifted below the main pattern
    y_max = np.max(measured)
    offset = -0.10 * y_max

    residual = (measured - background) - denoised
    residual_shifted = residual + offset

    fig = go.Figure()

    # Measured pattern
    fig.add_trace(go.Scatter(
        x=q,
        y=measured,
        mode="lines",
        name="Measured"
    ))

    # Denoised pattern
    fig.add_trace(go.Scatter(
        x=q,
        y=denoised,
        mode="lines",
        name="Denoised"
    ))

    # Posterior uncertainty band
    fig.add_trace(go.Scatter(
        x=np.concatenate([q, q[::-1]]),
        y=np.concatenate([
            denoised + uncertainty,
            (denoised - uncertainty)[::-1]
        ]),
        fill="toself",
        fillcolor="rgba(150,150,150,0.3)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="Posterior uncertainty"
    ))

    # Residual
    fig.add_trace(go.Scatter(
        x=q,
        y=residual_shifted,
        mode="lines",
        name="Residual",
        line=dict(color="lightgreen")
    ))

    fig.update_layout(
        autosize=False,
        width=1000,
        height=700,
        xaxis_title="q (Å⁻¹)",
        yaxis_title="Intensity (a.u.)",
        margin=dict(l=0, r=0, t=0, b=0, pad=0),
        legend=dict(
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top"
        ),
        xaxis=dict(domain=[0, 1]),
        yaxis=dict(domain=[0, 1])
    )

    # Save figure
    fig.write_image(output_folder / f"{label}_final.pdf")

    return fig


# Read all data files
q_ms = read_data("qms.dat")
q_sa = read_data("qsa.dat")
q_s = read_data("qs.dat")

i_ms = read_data("i_ms.dat")
p_ms = read_data("p_ms.dat")
pu_ms = read_data("pu_ms.dat")
b_ms = read_data("b_ms.dat")

i_sa = read_data("i_sa.dat")
p_sa = read_data("p_sa.dat")
pu_sa = read_data("pu_sa.dat")
b_sa = read_data("b_sa.dat")

i_s = read_data("i_s.dat")
p_s = read_data("p_s.dat")
pu_s = read_data("pu_s.dat")
b_s = read_data("b_s.dat")


# Create figures
fig_ms = make_neutron_plot(
    label="ms",
    q=q_ms,
    measured=i_ms,
    denoised=p_ms,
    uncertainty=pu_ms,
    background=b_ms
)

fig_sa = make_neutron_plot(
    label="sa",
    q=q_sa,
    measured=i_sa,
    denoised=p_sa,
    uncertainty=pu_sa,
    background=b_sa
)

fig_s = make_neutron_plot(
    label="s",
    q=q_s,
    measured=i_s,
    denoised=p_s,
    uncertainty=pu_s,
    background=b_s
)


# Show figures at the end
fig_ms.show()
fig_sa.show()
fig_s.show()