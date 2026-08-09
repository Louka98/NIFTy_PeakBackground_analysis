import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from scipy.optimize import curve_fit

from data_io import *
from plots import *
from helper_functions import *




#import plotly.io as pio
#print(type(background_comparison_fig))
#pio.renderers.default = "browser"
#background_comparison_fig.show()


####---- Fit window integrated Voigt peak area ----####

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

    lb = [0.0, q_peak - window / 3, dx * 1e-3, dx * 1e-3, -np.inf] #lower bounds for fitting parameters

    ub = [np.inf, q_peak + window / 3, window, window, np.inf] #upper bounds for fitting parameters

    try:
        popt, _ = curve_fit(voigt, x_m, y_m, p0=p0, bounds=(lb, ub), maxfev=50000)

        y_fit = voigt(x_m, *popt) #calcualte y values based on the fitted voigt parameters

        area = np.trapz(y_fit - popt[-1], x_m) #calculate area of fitted y without the background constant "c"
        sigma_area = trapezoid_area_uncertainty(x_m, s_m) #peak area calculation 

        return dict(area=area, sigma_area=sigma_area, x=x_m, y=y_m, fit=y_fit, sigma=s_m, popt=popt)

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

        peak_indices = get_peak_indices(q=x, y=nifty_peak_field, data_kind=kind) #finds peak centers

        y_nifty = measured - nifty_background #subtract nifty background from the measured intensity
        y_gsas = measured - gsas_background #subtract gsas background from the measured intensity

        selected_peaks = d["peaks_to_show"] 

        all_fit_results[d["label"]] = {}

        for i, p in enumerate(peak_indices):
            peak_number = i + 1

            if selected_peaks is not None and peak_number not in selected_peaks:
                continue

            q_peak = x[p] #get peak center 

            nifty_fit = fit_peak_area(x=x, y_subtracted=y_nifty, uncertainty=uncertainty, q_peak=q_peak, kind=kind) #calcuate area

            gsas_fit = fit_peak_area(x=x, y_subtracted=y_gsas, uncertainty=uncertainty, q_peak=q_peak, kind=kind) 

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



