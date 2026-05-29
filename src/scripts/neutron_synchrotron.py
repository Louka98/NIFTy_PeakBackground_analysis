import numpy as np
import plotly.graph_objects as go
import paths
import zipfile


####-------##### DATA paths etc ####------#####

data_folder = paths.data

synchrotron_zip = paths.data / "synchrotron_results.zip"
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron"

neutron_zip = paths.data / "neutron_results.zip"
neutron_data_folder = "neutron_results"
neutron_output_folder = paths.figures / "neutron"


####----Reading data

with zipfile.ZipFile(synchrotron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(neutron_zip, "r") as zf:
    zf.extractall(data_folder)




def read_array(folder, filename):
    return np.loadtxt(data_folder / folder / filename)


def get_y(array):
    if array.ndim == 1:
        return array
    return array[:, 1]


def get_x(array):
    if array.ndim == 1:
        return array
    return array[:, 0]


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

    fig.add_trace(go.Scatter(
        x=q,
        y=measured,
        mode="lines",
        name="Measured"
    ))

    fig.add_trace(go.Scatter(
        x=q,
        y=denoised,
        mode="lines",
        name="Reconstructed"
    ))

    fig.add_trace(go.Scatter(
        x=q,
        y=residual_shifted,
        mode="lines",
        name="Residual"
    ))
       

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
        name="Reconstruction uncertainty"
    ))

    style_figure(fig)

    output_name = output_folder / f"{label}_final.pdf"
    fig.write_image(output_name)

    return fig


##### SYNchrotron part

synchrotron_cases = [
    dict(
        label="1090",
        measured_file="10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_10salts_90background.dat",
        background_file="background_mean1090.dat",
        uncertainty_file="I_U1090.dat",
        q_file="q1090.dat",
    ),
    dict(
        label="2080",
        measured_file="20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_20salts_80background.dat",
        background_file="background_mean2080.dat",
        uncertainty_file="I_U2080.dat",
        q_file="q2080.dat",
    ),
    dict(
        label="5050",
        measured_file="50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_50salts_50background.dat",
        background_file="background_mean5050.dat",
        uncertainty_file="I_U5050.dat",
        q_file="q5050.dat",
    ),
    dict(
        label="8020",
        measured_file="80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_80salts_20background.dat",
        background_file="background_mean8020.dat",
        uncertainty_file="I_U8020.dat",
        q_file="q8020.dat",
    ),
]

synchrotron_figures = []

for case in synchrotron_cases:
    q = get_x(read_array(synchrotron_data_folder, case["q_file"]))
    measured = get_y(read_array(synchrotron_data_folder, case["measured_file"]))
    denoised = get_y(read_array(synchrotron_data_folder, case["denoised_file"]))
    background = get_y(read_array(synchrotron_data_folder, case["background_file"]))
    uncertainty = get_y(read_array(synchrotron_data_folder, case["uncertainty_file"]))

    fig = make_plot(
        label=case["label"],
        q=q,
        measured=measured,
        denoised=denoised,
        uncertainty=uncertainty,
        background=background,
        output_folder=synchrotron_output_folder,
    )

    synchrotron_figures.append(fig)

##### NEUTRON part

neutron_cases = [
    dict(
        label="ms",
        q_file="qms.dat",
        measured_file="i_ms.dat",
        denoised_file="p_ms.dat",
        uncertainty_file="pu_ms.dat",
        background_file="b_ms.dat",
    ),
    dict(
        label="sa",
        q_file="qsa.dat",
        measured_file="i_sa.dat",
        denoised_file="p_sa.dat",
        uncertainty_file="pu_sa.dat",
        background_file="b_sa.dat",
    ),
    dict(
        label="s",
        q_file="qs.dat",
        measured_file="i_s.dat",
        denoised_file="p_s.dat",
        uncertainty_file="pu_s.dat",
        background_file="b_s.dat",
    ),
]

neutron_figures = []

for case in neutron_cases:
    q = get_x(read_array(neutron_data_folder, case["q_file"]))
    measured = get_y(read_array(neutron_data_folder, case["measured_file"]))
    denoised = get_y(read_array(neutron_data_folder, case["denoised_file"]))
    uncertainty = get_y(read_array(neutron_data_folder, case["uncertainty_file"]))
    background = get_y(read_array(neutron_data_folder, case["background_file"]))

    fig = make_plot(
        label=case["label"],
        q=q,
        measured=measured,
        denoised=denoised,
        uncertainty=uncertainty,
        background=background,
        output_folder=neutron_output_folder,
    )

    neutron_figures.append(fig)