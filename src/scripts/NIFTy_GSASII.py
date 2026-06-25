import os
import math
import zipfile
from decimal import Decimal, ROUND_HALF_UP
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import voigt_profile
from plotly.subplots import make_subplots

import paths


####-------##### DATA paths etc ####------#####

data_folder = paths.data

synchrotron_zip = paths.data / "synchrotron_results.zip"
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron_NIFTy_GSASII"

neutron_zip = paths.data / "neutron_results.zip"
neutron_data_folder = "neutron_results"
neutron_output_folder = paths.figures / "neutron_NIFTy_GSASII"


gsas_zip = paths.data / "gsas_neutron_synchrotron.zip"
gsas_folder = "gsas_neutron_synchrotron"
gsas_output_folder = paths.figures / "gsas_neutron_synchrotron"


synchrotron_output_folder.mkdir(parents=True, exist_ok=True)
neutron_output_folder.mkdir(parents=True, exist_ok=True)
gsas_output_folder.mkdir(parents=True, exist_ok=True)


#extract the downloaded data from Zenodo:

with zipfile.ZipFile(synchrotron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(neutron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(gsas_zip, "r") as zf:
    zf.extractall(data_folder / gsas_folder)
    
    
    
####---- Helper functions ----####

def read_array(folder, filename):
    return np.loadtxt(data_folder / folder / filename)


def get_x(array):
    array = np.asarray(array)
    if array.ndim == 1:
        return array.astype(float)
    return array[:, 0].astype(float)


def get_y(array):
    array = np.asarray(array)
    if array.ndim == 1:
        return array.astype(float)
    return array[:, 1].astype(float)

def read_gsas_background(filename):
    return np.loadtxt(data_folder / gsas_folder / filename, skiprows=1)[:, -1]


def voigt(x, A, x0, sigma, gamma, c):
    return A * voigt_profile(x - x0, sigma, gamma) + c


def trapezoid_area_uncertainty(x, uncer):
    x = np.asarray(x, dtype=float)
    uncer = np.asarray(uncer, dtype=float)

    w = np.zeros_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])

    return np.sqrt(np.sum((w * uncer) ** 2))


def _round_half_up(x, ndigits=0):
    x_dec = Decimal(str(x))
    if ndigits >= 0:
        quant = Decimal("1e-" + str(ndigits))
    else:
        quant = Decimal("1e" + str(-ndigits))
    return x_dec.quantize(quant, rounding=ROUND_HALF_UP)


def format_with_uncertainty(value, uncertainty):
    if uncertainty is None or not np.isfinite(uncertainty):
        return f"${value}$"

    value = float(value)
    uncertainty = abs(float(uncertainty))

    if uncertainty == 0:
        return f"${value}$"

    exponent = math.floor(math.log10(uncertainty))
    scaled = uncertainty / (10 ** exponent)
    first_digit = int(scaled)

    sig_figs = 2 if first_digit in (1, 2) else 1
    decimals = -exponent + (sig_figs - 1)

    rounded_unc = _round_half_up(uncertainty, decimals)
    rounded_val = _round_half_up(value, decimals)

    if decimals > 0:
        val_str = f"{rounded_val:.{decimals}f}"
        unc_str = f"{rounded_unc:.{decimals}f}"
    else:
        val_str = f"{rounded_val:.0f}"
        unc_str = f"{rounded_unc:.0f}"

    return f"${val_str} \\pm {unc_str}$"


####---- Read GSAS-II backgrounds ----####

d1090 = read_gsas_background("bckg1090.txt")
d2080 = read_gsas_background("bckg2080.txt")
d5050 = read_gsas_background("bckg5050.txt")
d8020 = read_gsas_background("bckg8020.txt")

ds = read_gsas_background("silicon.txt")
dsa = read_gsas_background("silicon_anatoliy.txt")
dms = read_gsas_background("silicon_mcstas.txt")


####---- Define data files ----####

synchrotron_cases = [
    dict(
        label="1090",
        x_file="q1090.dat",
        measured_file="10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean1090.dat",
        nifty_uncertainty_file="I_U1090.dat",
        gsas_background=d1090,
        peaks_to_show=[1, 6],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_10salts_90background.dat"
        
    ),
    dict(
        label="2080",
        x_file="q2080.dat",
        measured_file="20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean2080.dat",
        nifty_uncertainty_file="I_U2080.dat",
        gsas_background=d2080,
        peaks_to_show=[3, 5],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_20salts_80background.dat"
    ),
    dict(
        label="5050",
        x_file="q5050.dat",
        measured_file="50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean5050.dat",
        nifty_uncertainty_file="I_U5050.dat",
        gsas_background=d5050,
        peaks_to_show=[2, 8],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_50salts_50background.dat"
    ),
    dict(
        label="8020",
        x_file="q8020.dat",
        measured_file="80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean8020.dat",
        nifty_uncertainty_file="I_U8020.dat",
        gsas_background=d8020,
        peaks_to_show=[3, 13],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_80salts_20background.dat"
    ),
]


neutron_cases = [
    dict(
        label="s",
        x_file="qs.dat",
        measured_file="i_s.dat",
        nifty_background_file="b_s.dat",
        nifty_uncertainty_file="pu_s.dat",
        gsas_background=ds,
        peaks_to_show=[2, 5],
        kind="neutron",
        nifty_peak_file="p_s.dat"
        
    ),
    dict(
        label="sa",
        x_file="qsa.dat",
        measured_file="i_sa.dat",
        nifty_background_file="b_sa.dat",
        nifty_uncertainty_file="pu_sa.dat",
        gsas_background=dsa,
        peaks_to_show=[1, 11],
        kind="neutron",
        nifty_peak_file="p_sa.dat"
    ),
    dict(
        label="ms",
        x_file="qms.dat",
        measured_file="i_ms.dat",
        nifty_background_file="b_ms.dat",
        nifty_uncertainty_file="pu_ms.dat",
        gsas_background=dms,
        peaks_to_show=[3, 4],
        kind="neutron",
        nifty_peak_file="p_ms.dat"
    ),
]


####---- Load datasets ----####

def load_comparison_case(case, folder):
    x_array = read_array(folder, case["x_file"])
    measured_array = read_array(folder, case["measured_file"])
    nifty_background_array = read_array(folder, case["nifty_background_file"])
    nifty_uncertainty_array = read_array(folder, case["nifty_uncertainty_file"])
    nifty_peak_array = read_array(folder, case["nifty_peak_file"])


    x = get_x(x_array)
    measured = get_y(measured_array)
    nifty_background = get_y(nifty_background_array)
    nifty_uncertainty = get_y(nifty_uncertainty_array)
    gsas_background = np.asarray(case["gsas_background"], dtype=float)
    nifty_peak_field = get_y(nifty_peak_array)

    if not (
        len(x)
        == len(measured)
        == len(nifty_background)
        == len(nifty_uncertainty)
        == len(gsas_background)
    ):
        raise ValueError(
            f"Length mismatch for {case['label']}: "
            f"x={len(x)}, measured={len(measured)}, "
            f"NIFTy background={len(nifty_background)}, "
            f"NIFTy uncertainty={len(nifty_uncertainty)}, "
            f"GSAS-II background={len(gsas_background)}"
        )

    return dict(
        label=case["label"],
        kind=case["kind"],
        x=x,
        measured=measured,
        nifty_background=nifty_background,
        nifty_uncertainty=nifty_uncertainty,
        gsas_background=gsas_background,
        peaks_to_show=case["peaks_to_show"],
        nifty_peak_field=nifty_peak_field
    )


datasets = []

for case in synchrotron_cases:
    datasets.append(load_comparison_case(case, synchrotron_data_folder))

for case in neutron_cases:
    datasets.append(load_comparison_case(case, neutron_data_folder))


####---- Plot seven-panel background comparison ----####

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
        vertical_spacing=0.10,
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
    width=1300,
    height=950,

    font=dict(
        family="Times New Roman",
        size=18,
        color="black"
    ),

    margin=dict(
        l=120,
        r=230,
        t=50,
        b=110
    ),

    legend=dict(
        font=dict(size=18),
        x=1.03,
        y=0.32,
        xanchor="left",
        yanchor="middle",
        bgcolor="rgba(255,255,255,0)"
    ),

    annotations=[
        dict(
            text="Intensity (a.u.)",
            x=-0.075,
            y=0.5,
            xref="paper",
            yref="paper",
            textangle=-90,
            showarrow=False,
            font=dict(size=28, family="Times New Roman", color="black")
        ),
        dict(
            text="q (Å<sup>−1</sup>)",
            x=0.5,
            y=-0.08,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=28, family="Times New Roman", color="black")
        )
    ]
)

    fig.update_xaxes(title_text=None, tickfont=dict(size=18))
    fig.update_yaxes(title_text=None, tickfont=dict(size=18))

    output_path = output_folder / "nifty_gsas_background_comparison.pdf"
    fig.write_image(output_path)

    return fig


background_comparison_fig = make_background_comparison_figure(
    datasets=datasets,
    output_folder=gsas_output_folder,
)
import plotly.io as pio
print(type(background_comparison_fig))
pio.renderers.default = "browser"
background_comparison_fig.show()

####---- Peak detection ----####

####---- Peak detection from NIFTy diffraction field ----####

def get_peak_indices_for_comparison(x, nifty_peak_field, kind):
    x = np.asarray(x, dtype=float)
    y = np.asarray(nifty_peak_field, dtype=float)

    if kind == "synchrotron":
        peaks, _ = find_peaks(
            y,
            prominence=0.01 * np.max(y),
            distance=10,
        )
        peaks = peaks[(x[peaks] >= 1.9) & (x[peaks] <= 8.6)]
        return peaks

    if kind == "neutron":
        peaks, _ = find_peaks(
            y,
            prominence=0.05 * np.max(y),
            distance=10,
        )
        return peaks

    raise ValueError(f"Unknown kind: {kind}")


####---- Fit window-integrated Voigt peak area ----####

def fit_peak_area(x, y_subtracted, uncertainty, q_peak, kind):
    if kind == "synchrotron":
        window = 0.03
    elif kind == "neutron":
        window = 0.2
    else:
        raise ValueError(f"Unknown kind: {kind}")

    sigma0 = 0.01
    gamma0 = 0.01
    dx = x[1] - x[0]

    mask = (x >= q_peak - window) & (x <= q_peak + window)

    x_m = x[mask]
    y_m = y_subtracted[mask]
    s_m = uncertainty[mask]

    if len(x_m) < 5:
        return None

    baseline0 = np.median(y_m)
    A0 = np.trapz(np.clip(y_m - baseline0, 0, None), x_m)

    p0 = [A0, q_peak, sigma0, gamma0, baseline0]

    lb = [
        0.0,
        q_peak - window / 3,
        dx * 1e-3,
        dx * 1e-3,
        -np.inf,
    ]

    ub = [
        np.inf,
        q_peak + window / 3,
        window,
        window,
        np.inf,
    ]

    try:
        popt, _ = curve_fit(
            voigt,
            x_m,
            y_m,
            p0=p0,
            bounds=(lb, ub),
            maxfev=50000,
        )

        y_fit = voigt(x_m, *popt)

        area = np.trapz(y_fit - popt[-1], x_m)
        sigma_area = trapezoid_area_uncertainty(x_m, s_m)

        return dict(
            area=area,
            sigma_area=sigma_area,
            x=x_m,
            y=y_m,
            fit=y_fit,
            sigma=s_m,
            popt=popt,
        )

    except (RuntimeError, ValueError):
        return None


####---- Compare NIFTy and GSAS-II peak areas ----####

def compare_peak_areas_after_background_subtraction(datasets):
    rows = []
    all_fit_results = {}

    for d in datasets:
        x = np.asarray(d["x"], dtype=float)
        measured = np.asarray(d["measured"], dtype=float)
        nifty_peak_field = np.asarray(d["nifty_peak_field"], dtype=float)
        nifty_background = np.asarray(d["nifty_background"], dtype=float)
        gsas_background = np.asarray(d["gsas_background"], dtype=float)
        uncertainty = np.asarray(d["nifty_uncertainty"], dtype=float)
        kind = d["kind"]

        peak_indices = get_peak_indices_for_comparison(
            x=x,
            nifty_peak_field=nifty_peak_field,
            kind=kind,
        )

        y_nifty = measured - nifty_background
        y_gsas = measured - gsas_background

        selected_peaks = d["peaks_to_show"]

        all_fit_results[d["label"]] = {}

        for i, p in enumerate(peak_indices):
            peak_number = i + 1

            if selected_peaks is not None and peak_number not in selected_peaks:
                continue

            q_peak = x[p]

            nifty_fit = fit_peak_area(
                x=x,
                y_subtracted=y_nifty,
                uncertainty=uncertainty,
                q_peak=q_peak,
                kind=kind,
            )

            gsas_fit = fit_peak_area(
                x=x,
                y_subtracted=y_gsas,
                uncertainty=uncertainty,
                q_peak=q_peak,
                kind=kind,
            )

            if nifty_fit is None or gsas_fit is None:
                continue

            A_nifty = nifty_fit["area"]
            A_gsas = gsas_fit["area"]

            sigma_nifty = nifty_fit["sigma_area"]
            sigma_gsas = gsas_fit["sigma_area"]

            delta_A = A_nifty - A_gsas
            delta_A_percent = 100 * delta_A / A_gsas if A_gsas != 0 else np.nan

            rows.append(
                dict(
                    Dataset=d["label"],
                    Kind=kind,
                    Peak=peak_number,
                    q=q_peak,
                    A_GSAS=A_gsas,
                    sigma_GSAS=sigma_gsas,
                    A_NIFTy=A_nifty,
                    sigma_NIFTy=sigma_nifty,
                    Delta_A=delta_A,
                    Delta_A_percent=delta_A_percent,
                )
            )

            all_fit_results[d["label"]][peak_number] = {
                "q": q_peak,
                "NIFTy": nifty_fit,
                "GSAS-II": gsas_fit,
            }

    return pd.DataFrame(rows), all_fit_results


####---- LaTeX table ----####

def make_peak_area_latex_table(df, output_folder):
    table = pd.DataFrame({
        "Dataset": df["Dataset"],
        "Peak": [f"${int(p)}$" for p in df["Peak"]],
        r"$q$ (\AA$^{-1}$)": [f"${q:.2f}$" for q in df["q"]],

        r"$A_{\mathrm{GSAS-II}}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(df["A_GSAS"], df["sigma_GSAS"])
        ],

        r"$A_{\mathrm{NIFTy}}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(df["A_NIFTy"], df["sigma_NIFTy"])
        ],

        r"$\Delta A$": [f"${x:.3g}$" for x in df["Delta_A"]],
        r"$\Delta A$ (\%)": [f"${x:.1f}$" for x in df["Delta_A_percent"]],
    })

    latex_path = output_folder / "peak_area_nifty_vs_gsasii_table.tex"

    table.to_latex(
        latex_path,
        index=False,
        escape=False,
    )

    return table


peak_area_comparison, peak_fit_results = compare_peak_areas_after_background_subtraction(datasets)
peak_area_pub_table = make_peak_area_latex_table(
    df=peak_area_comparison,
    output_folder=gsas_output_folder,
)
