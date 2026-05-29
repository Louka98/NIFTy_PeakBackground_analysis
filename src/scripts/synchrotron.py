import numpy as np
import plotly.graph_objects as go
import paths
import zipfile


data_zip = paths.data / "synchrotron_results.zip"
output_folder = paths.figures / "synchrotron"
data_folder = paths.data
unzipped_folder = "synchrotron_results"

figures = []


with zipfile.ZipFile(data_zip, "r") as zf:
    zf.extractall(data_folder)



def read_file(filename):
    return np.loadtxt(data_folder / unzipped_folder / filename)


def make_plot(label, measured_file, denoised_file, background_file, uncertainty_file, q_file):
   
    measured = read_file(measured_file)
    denoised = read_file(denoised_file)
    background = read_file(background_file)
    uncertainty = read_file(uncertainty_file)
    q = read_file(q_file)


    if q.ndim == 1:
        x = q
    else:
        x = q[:, 0]

    measured_y = measured[:, 1]  #intensity column
    denoised_y = denoised[:, 1]

    if background.ndim == 1:
        background_y = background
    else:
        background_y = background[:, 1]

    if uncertainty.ndim == 1:
        uncertainty_y = uncertainty
    else:
        uncertainty_y = uncertainty[:, 1]

    # Residual shifted to the bottom
    y_max = np.max(measured_y)
    offset = -0.10 * y_max
    residual = (measured_y - background_y) - denoised_y
    residual_shifted = residual + offset

    # Create figure
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=measured_y,
        mode="lines",
        name="Measured"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=denoised_y,
        mode="lines",
        name="denoised"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=residual_shifted,
        mode="lines",
        name="residual"
    ))

    fig.add_trace(go.Scatter(
        x=np.concatenate([x, x[::-1]]),
        y=np.concatenate([
            denoised_y + uncertainty_y,
            (denoised_y - uncertainty_y)[::-1]
        ]),
        fill="toself",
        fillcolor="rgba(150,150,150,0.3)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="Posterior uncertainty"
    ))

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
        x=0.98,
        y=0.98,
        xanchor="right",
        yanchor="top"
    )
    )

    fig.update_xaxes(
        tickfont=dict(size=16),
        showgrid=True,
        zeroline=True
    )

    fig.update_yaxes(
        tickfont=dict(size=16),
        showgrid=False,
        zeroline=False
    )
    output_name = output_folder / f"{label}_final.pdf"
    fig.write_image(output_name)

    figures.append(fig)


# 10 salt / 90 background
make_plot(
    label="1090",
    measured_file="10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
    denoised_file="Denoised_data_10salts_90background.dat",
    background_file="background_mean1090.dat",
    uncertainty_file="I_U1090.dat",
    q_file="q1090.dat",
)

# 20 salt / 80 background
make_plot(
    label="2080",
    measured_file="20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
    denoised_file="Denoised_data_20salts_80background.dat",
    background_file="background_mean2080.dat",
    uncertainty_file="I_U2080.dat",
    q_file="q2080.dat",
)

# 50 salt / 50 background
make_plot(
    label="5050",
    measured_file="50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
    denoised_file="Denoised_data_50salts_50background.dat",
    background_file="background_mean5050.dat",
    uncertainty_file="I_U5050.dat",
    q_file="q5050.dat",
)

# 80 salt / 20 background
make_plot(
    label="8020",
    measured_file="80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
    denoised_file="Denoised_data_80salts_20background.dat",
    background_file="background_mean8020.dat",
    uncertainty_file="I_U8020.dat",
    q_file="q8020.dat",
)


#for fig in figures:
#    fig.show()