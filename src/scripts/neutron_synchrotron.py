import os
import math
import zipfile
from decimal import Decimal, ROUND_HALF_UP
import matplotlib
matplotlib.use("MacOSX")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import voigt_profile

import paths



####-------##### DATA paths etc ####------#####

data_folder = paths.data

synchrotron_zip = paths.data / "synchrotron_results.zip"
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron"

neutron_zip = paths.data / "neutron_results.zip"
neutron_data_folder = "neutron_results"
neutron_output_folder = paths.figures / "neutron"

synchrotron_output_folder.mkdir(parents=True, exist_ok=True)
neutron_output_folder.mkdir(parents=True, exist_ok=True)


####---- Reading data ----####

with zipfile.ZipFile(synchrotron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(neutron_zip, "r") as zf:
    zf.extractall(data_folder)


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


def get_synchrotron_measured_uncertainty(measured_array):
    """
    Synchrotron measured files are .xye files.

    Expected columns:
        column 0: x / q / 2theta
        column 1: measured intensity
        column 2: measured uncertainty

    If your uncertainty is actually in column 1, change [:, 2] to [:, 1].
    """
    measured_array = np.asarray(measured_array)

    if measured_array.ndim != 2 or measured_array.shape[1] < 3:
        raise ValueError(
            "Synchrotron measured uncertainty expected in column 2 "
            "of a 3-column .xye file."
        )

    return measured_array[:, 2].astype(float)


def get_peak_indices(q, y, data_kind):
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)

    if data_kind == "synchrotron":
        peaks, properties = find_peaks(
            y,
            prominence=0.01 * np.max(y),
            distance=10
        )

        peaks = peaks[(q[peaks] >= 1.9) & (q[peaks] <= 8.6)]
        return peaks

    elif data_kind == "neutron":
        peaks, properties = find_peaks(
            y,
            prominence=0.05 * np.max(y),
            distance=10
        )

        return peaks

    else:
        raise ValueError(f"Unknown data_kind: {data_kind}")


def load_case_data(case, data_folder_name, data_kind):
    q_array = read_array(data_folder_name, case["q_file"])
    measured_array = read_array(data_folder_name, case["measured_file"])
    denoised_array = read_array(data_folder_name, case["denoised_file"])
    background_array = read_array(data_folder_name, case["background_file"])
    uncertainty_array = read_array(data_folder_name, case["uncertainty_file"])

    q = get_x(q_array)
    measured = get_y(measured_array)
    denoised = get_y(denoised_array)
    background = get_y(background_array)

    if data_kind == "synchrotron":
        measured_uncertainty = get_synchrotron_measured_uncertainty(measured_array)
    elif data_kind == "neutron":
        measured_uncertainty = get_y(uncertainty_array)
    else:
        raise ValueError(f"Unknown data_kind: {data_kind}")

    fitted_uncertainty = get_y(uncertainty_array)

    return {
        "label": case["label"],
        "q": q,
        "measured": measured,
        "denoised": denoised,
        "background": background,
        "measured_uncertainty": measured_uncertainty,
        "fitted_uncertainty": fitted_uncertainty,
    }


####---- Plotting functions ----####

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

    output_name = output_folder / f"{label}_final.pdf"
    fig.write_image(output_name)
    #fig.show()

    return fig

####---- Peak area analysis ----####

def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, synchrotron):
    
    if synchrotron:    
            #synch
            window = 0.03
            sigma0 = 0.01
            gamma0 = 0.01
            
    else:        
         #neutron
            window = 0.2
            sigma0 = 0.01
            gamma0 = 0.01
    
    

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

    data = load_case_data(case, data_folder_name, data_kind)

    x_measured = np.asarray(data["q"], dtype=float)
    y_measured = np.asarray(data["measured"] - data["background"], dtype=float)
    uncer_measured = np.asarray(data["measured_uncertainty"], dtype=float)

    x_fitted = np.asarray(data["q"], dtype=float)
    y_fitted = np.asarray(data["denoised"], dtype=float)
    uncer_fitted = np.asarray(data["fitted_uncertainty"], dtype=float)

    peak_indices = get_peak_indices(
        q=x_fitted,
        y=y_fitted,
        data_kind=data_kind
    )

    measured_areas = []
    measured_sigma_areas = []
    fitted_areas = []
    fitted_sigma_areas = []

    fit_params_measured = []
    fit_params_fitted = []

    peak_numbers = []
    peak_centers = []

    dx_measured = x_measured[1] - x_measured[0]
    dx_fitted = x_fitted[1] - x_fitted[0]

    for i, p in enumerate(peak_indices):
        x_peak = x_measured[p]

        mask_m = (x_measured >= x_peak - window) & (x_measured <= x_peak + window)
        mask_f = (x_fitted >= x_peak - window) & (x_fitted <= x_peak + window) 

        x_m = x_measured[mask_m]
        y_m = y_measured[mask_m]
        s_m = uncer_measured[mask_m]

        x_f = x_fitted[mask_f]
        y_f = y_fitted[mask_f]
        s_f = uncer_fitted[mask_f]

        if len(x_m) < 5 or len(x_f) < 5:
            continue

        base_m = np.median(y_m)
        base_f = np.median(y_f)

        A0_m = max(np.max(y_m) - base_m, 1e-12)
        A0_f = max(np.max(y_f) - base_f, 1e-12)

        p0_m = [A0_m, x_peak, sigma0, gamma0, base_m]
        p0_f = [A0_f, x_peak, sigma0, gamma0, base_f]

        lb_m = [0.0, x_peak - window / 3, dx_measured * 1e-3, dx_measured * 1e-3, -np.inf]
        ub_m = [np.inf, x_peak + window / 3, window, window, np.inf]

        lb_f = [0.0, x_peak - window / 3, dx_fitted * 1e-3, dx_fitted * 1e-3, -np.inf]
        ub_f = [np.inf, x_peak + window / 3, window, window, np.inf]

        try:
            popt_m, _ = curve_fit(
                voigt,
                x_m,
                y_m,
                p0=p0_m,
                bounds=(lb_m, ub_m),
                maxfev=50000
            )

            popt_f, _ = curve_fit(
                voigt,
                x_f,
                y_f,
                p0=p0_f,
                bounds=(lb_f, ub_f),
                maxfev=50000
            )

            y_fit_m = voigt(x_m, *popt_m)
            y_fit_f = voigt(x_f, *popt_f)

            A_m = np.trapz(y_fit_m - popt_m[-1], x_m)
            A_f = np.trapz(y_fit_f - popt_f[-1], x_f)

            sA_m = trapezoid_area_uncertainty(x_m, s_m)
            sA_f = trapezoid_area_uncertainty(x_f, s_f)

            measured_areas.append(A_m)
            measured_sigma_areas.append(sA_m)
            fitted_areas.append(A_f)
            fitted_sigma_areas.append(sA_f)

            fit_params_measured.append({
                "peak_number": i + 1,
                "x": x_m,
                "y": y_m,
                "sigma": s_m,
                "fit": y_fit_m,
                "popt": popt_m
            })

            fit_params_fitted.append({
                "peak_number": i + 1,
                "x": x_f,
                "y": y_f,
                "sigma": s_f,
                "fit": y_fit_f,
                "popt": popt_f
            })

            peak_numbers.append(i + 1)
            peak_centers.append(x_peak)

        except (RuntimeError, ValueError):
            continue
    print("Detected peaks:", len(peak_indices))
    print("Fitted peaks:", [d["peak_number"] for d in fit_params_measured])
    print("Requested peaks:", peaks_to_show)
    measured_areas = np.array(measured_areas)
    fitted_areas = np.array(fitted_areas)
    measured_sigma_areas = np.array(measured_sigma_areas)
    fitted_sigma_areas = np.array(fitted_sigma_areas)

    delta = fitted_areas - measured_areas
    sigma_delta = np.sqrt(measured_sigma_areas**2 + fitted_sigma_areas**2)
    z = delta / sigma_delta

    delta = np.array([
        abs(v) if f"{v:.2f}" == "-0.00" else v
        for v in delta
    ])

    pm = r"\pm"
    sigma = r"\sigma"

    df_pub = pd.DataFrame({
        "Peak": [f"${p}$" for p in peak_numbers],
        "q (Å⁻¹)": [f"${x:.1f}$" for x in peak_centers],

        rf"$A_{{\mathrm{{meas}}}} {pm} {sigma}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(measured_areas, measured_sigma_areas)
        ],

        rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(fitted_areas, fitted_sigma_areas)
        ],

        rf"$\Delta {pm} {sigma}$": [
            format_with_uncertainty(d, u)
            for d, u in zip(np.abs(delta), sigma_delta)
        ],

        r"$z$": [f"${x:.2f}$" for x in z]
    })

    fig, ax = plt.subplots(
        2 * len(peaks_to_show),
        2,
        figsize=(9, 5.5 * len(peaks_to_show))  ####### tb changed
    )

    if len(peaks_to_show) == 1:
        ax = np.array([ax])

    for i, peak_no in enumerate(peaks_to_show):
        idx_plot = next(
            (j for j, d in enumerate(fit_params_measured)
             if d["peak_number"] == peak_no),
            None
        )

        if idx_plot is None:
            print(f"Peak #{peak_no} was not successfully fitted.")
            continue

        d_m = fit_params_measured[idx_plot]
        d_f = fit_params_fitted[idx_plot]

        residual_m = d_m["y"] - d_m["fit"]
        residual_f = d_f["y"] - d_f["fit"]

        r0 = 2 * i
        r1 = r0 + 1
        

        
        
        ax[r0, 0].plot(d_m["x"], d_m["fit"], lw=2, color="C1", label="Voigt fit")
        ax[r0, 0].axhline(d_m["popt"][-1], ls="--", lw=1, color="C0", label="Baseline")
        ax[r0, 0].errorbar(d_m["x"], d_m["y"], yerr=d_m["sigma"], fmt="o", ms=4, color="C0", label="Measured data")
        ax[r0, 0].set_title(f"Measured peak {peak_no}")
        ax[r0, 0].text(0.02, 0.95, f"({chr(97 + 4*i)})", transform=ax[r0, 0].transAxes, va="top")

        if i == 0:
            ax[r0, 0].legend(fontsize=8)
            
        ax[r0, 1].fill_between(
        d_f["x"],
        d_f["fit"] - d_f["sigma"],
        d_f["fit"] + d_f["sigma"],
        alpha=0.25,
        label="Posterior uncertainty"
         )    

        ax[r0, 1].plot(d_f["x"], d_f["fit"], lw=2, color="C1", label="Voigt fit")
        ax[r0, 1].axhline(d_f["popt"][-1], ls="--", lw=1, color="C0", label="Baseline")
        ax[r0, 1].errorbar(d_f["x"], d_f["y"], yerr=d_f["sigma"], fmt="o", ms=4, color="C0", label="Denoised data")
        ax[r0, 1].set_title(f"Reconstructed peak {peak_no}")
        ax[r0, 1].text(0.02, 0.95, f"({chr(98 + 4*i)})", transform=ax[r0, 1].transAxes, va="top")

        if i == 0:
            ax[r0, 1].legend(fontsize=8)

        ax[r1, 0].axhline(0, ls="--", lw=1, color="C0")
        ax[r1, 0].plot(d_m["x"], residual_m, "o-", ms=3, color="C0")
        ax[r1, 0].set_title(f"Residuals: measured peak {peak_no}")
        ax[r1, 0].set_xlabel("q (Å$^{-1}$)")
        ax[r1, 0].set_ylabel("Data - fit")
        ax[r1, 0].text(0.02, 0.95, f"({chr(99 + 4*i)})", transform=ax[r1, 0].transAxes, va="top")

        ax[r1, 1].axhline(0, ls="--", lw=1, color="C0")
        ax[r1, 1].plot(d_f["x"], residual_f, "o-", ms=3, color="C0")
        ax[r1, 1].set_title(f"Residuals: reconstructed peak {peak_no}")
        ax[r1, 1].set_xlabel("q (Å$^{-1}$)")
        ax[r1, 1].set_ylabel("Data - fit")
        ax[r1, 1].text(0.02, 0.95, f"({chr(100 + 4*i)})", transform=ax[r1, 1].transAxes, va="top")

    fig.tight_layout()
    plt.show()

    return df_pub, fig


##### SYNCHROTRON part #####

synchrotron_cases = [
    dict(
        label="1090",
        measured_file="10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_10salts_90background.dat",
        background_file="background_mean1090.dat",
        uncertainty_file="I_U1090.dat",
        q_file="q1090.dat",
        peaks_to_show=[1, 6]
    ),
    dict(
        label="2080",
        measured_file="20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_20salts_80background.dat",
        background_file="background_mean2080.dat",
        uncertainty_file="I_U2080.dat",
        q_file="q2080.dat",
        peaks_to_show=[3, 5]
    ),
    dict(
        label="5050",
        measured_file="50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_50salts_50background.dat",
        background_file="background_mean5050.dat",
        uncertainty_file="I_U5050.dat",
        q_file="q5050.dat",
        peaks_to_show=[2, 8]
    ),
    dict(
        label="8020",
        measured_file="80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        denoised_file="Denoised_data_80salts_20background.dat",
        background_file="background_mean8020.dat",
        uncertainty_file="I_U8020.dat",
        q_file="q8020.dat",
        peaks_to_show=[3, 13]
    ),
]

synchrotron_figures = []
synchrotron_analysis = {}

for case in synchrotron_cases:
    data = load_case_data(
        case=case,
        data_folder_name=synchrotron_data_folder,
        data_kind="synchrotron"
    )

    fig = make_plot(
        label=case["label"],
        q=data["q"],
        measured=data["measured"],
        denoised=data["denoised"],
        uncertainty=data["fitted_uncertainty"],
        background=data["background"],
        output_folder=synchrotron_output_folder,
        
    )
    
    synchrotron_figures.append(fig)

    df_pub, peak_fig = analyze_signal(
        case=case,
        data_folder_name=synchrotron_data_folder,
        data_kind="synchrotron",
        peaks_to_show=case["peaks_to_show"], synchrotron=True
    )
    
    peak_fig.savefig(
    synchrotron_output_folder / f"{case['label']}_peak_validation.pdf",
    bbox_inches="tight",
    dpi=600
      )
    plt.close(peak_fig)
    synchrotron_analysis[case["label"]] = {
        "table": df_pub,
        "figure": peak_fig
    }


##### NEUTRON part #####

neutron_cases = [
    dict(
        label="ms",
        q_file="qms.dat",
        measured_file="i_ms.dat",
        denoised_file="p_ms.dat",
        uncertainty_file="pu_ms.dat",
        background_file="b_ms.dat",
        peaks_to_show=[3, 4],
    ),
    dict(
        label="sa",
        q_file="qsa.dat",
        measured_file="i_sa.dat",
        denoised_file="p_sa.dat",
        uncertainty_file="pu_sa.dat",
        background_file="b_sa.dat",
        peaks_to_show=[1, 11],
    ),
    dict(
        label="s",
        q_file="qs.dat",
        measured_file="i_s.dat",
        denoised_file="p_s.dat",
        uncertainty_file="pu_s.dat",
        background_file="b_s.dat",
        peaks_to_show=[2, 5],
    ),
]

neutron_figures = []
neutron_analysis = {}

for case in neutron_cases:
    data = load_case_data(
        case=case,
        data_folder_name=neutron_data_folder,
        data_kind="neutron"
    )

    fig = make_plot(
        label=case["label"],
        q=data["q"],
        measured=data["measured"],
        denoised=data["denoised"],
        uncertainty=data["fitted_uncertainty"],
        background=data["background"],
        output_folder=neutron_output_folder,
    )

    neutron_figures.append(fig)

    df_pub, peak_fig = analyze_signal(
        case=case,
        data_folder_name=neutron_data_folder,
        data_kind="neutron",
        peaks_to_show=case["peaks_to_show"], 
        synchrotron=False
    )
    
    peak_fig.savefig(
    neutron_output_folder / f"{case['label']}_peak_validation.pdf",
    bbox_inches="tight",
    dpi=600
     )
    plt.close(peak_fig)
    neutron_analysis[case["label"]] = {
        "table": df_pub,
        "figure": peak_fig
    }