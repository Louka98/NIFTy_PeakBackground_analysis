
from pathlib import Path
import warnings
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import paths
from data_io import load_case_data


def gaussian_profile(x, area, center, sigma, baseline):
    return area * np.exp(-0.5 * ((x - center) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma) + baseline


def relative_percent(areas, errors):
    total = areas.sum()
    relative = areas / total
    variance_other = np.maximum(np.sum(errors**2) - errors**2, 0)
    uncertainty = np.sqrt((1 - relative)**2 * errors**2 + relative**2 * variance_other) / total
    return 100 * relative, 100 * uncertainty


def fit_peak(x, y, uncertainty, center, window, sigma0, rng, draws):
    mask = np.abs(x - center) <= window
    xr, yr = x[mask], y[mask]
    sr = None if uncertainty is None else uncertainty[mask]
    if len(xr) < 6:
        raise ValueError(f"Too few points near {center:.5f}.")
    baseline = np.median(yr)
    initial_area = max(yr.max() - baseline, 1e-12) * np.sqrt(2 * np.pi) * sigma0
    p0 = [initial_area, center, sigma0, baseline]
    lower = [0, center - window / 3, np.min(np.diff(xr)) * 1e-3, -np.inf]
    upper = [np.inf, center + window / 3, window, np.inf]
    popt, _ = curve_fit(gaussian_profile, xr, yr, p0=p0, bounds=(lower, upper), maxfev=50000)
    fitted = gaussian_profile(xr, *popt)
  
    if sr is None:
        return {"area": popt[0], "error": np.nan, "center": popt[1], "x": xr, "y": yr, "sigma": None, "fit": fitted}

    simulated_areas = []
    for _ in range(draws):
        simulated = fitted + rng.normal(0, sr)
        try:
            params, _ = curve_fit(gaussian_profile, xr, simulated, p0=popt, bounds=(lower, upper), maxfev=50000)
            simulated_areas.append(params[0])
        except (RuntimeError, ValueError):
            continue
    if len(simulated_areas) < max(2, int(np.ceil(0.8 * draws))):
        raise RuntimeError(f"Too many uncertainty-fit failures near {center:.5f}.")
    if len(simulated_areas) != draws:
        warnings.warn(f"Only {len(simulated_areas)}/{draws} uncertainty fits succeeded near {center:.5f}.")
    return {"area": popt[0], "error": np.std(simulated_areas, ddof=1), "center": popt[1], "x": xr, "y": yr, "sigma": sr, "fit": fitted}


def format_uncertainty(value, uncertainty):
    #shows 2 uncertainty digits

    if not np.isfinite(value):
        return "--"
    if not np.isfinite(uncertainty):
        return f"{value:.4g} [u n/a]"
    if uncertainty < 0:
        raise ValueError("Uncertainty cannot be negative.")
    if uncertainty == 0:
        return f"{value:.6g}(0)"
    
    error = Decimal(str(uncertainty))
    quantum = Decimal(1).scaleb(error.adjusted() - 1)
    error = error.quantize(quantum, rounding=ROUND_HALF_UP)
    quantum = Decimal(1).scaleb(error.adjusted() - 1)
    error = error.quantize(quantum, rounding=ROUND_HALF_UP)
    rounded = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    decimals = max(0, -quantum.as_tuple().exponent)
    last_digits = int(error * Decimal(10)**decimals)
    return f"{rounded:.{decimals}f}({last_digits})"


def save_latex_table(df, filename):

    headings = {
        'Peak no.': 'Peak no.',
        'Q_corr (1/A)': '$Q_{\\mathrm{corr}}$ ($\\mathrm{\\AA}^{-1}$)',
        'A_corr': '$A_{\\mathrm{corr}}$',
        'A_NIFTy': '$A_{\\mathrm{NIFTy}}$',
        'r_corr (%)': '$r_{\\mathrm{corr}}$ (\\%)',
        'r_NIFTy (%)': '$r_{\\mathrm{NIFTy}}$ (\\%)',
        'd_A (%)': '$d_A$ (\\%)',
        'r_FP-bg (%)': '$r_{\\mathrm{FP-bg}}$ (\\%)',
    }
    lines = [r"\begin{tabular}{" + "r" * len(df.columns) + "}", r"\hline", " & ".join(headings[column] for column in df.columns) + r" \\", r"\hline"]
    lines.extend(" & ".join(str(value) for value in row) + r" \\" for row in df.itertuples(index=False, name=None))
    lines.extend([r"\hline", r"\end{tabular}"])
    Path(filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table_image(df, filename, title):
    fig, ax = plt.subplots(figsize=(max(12, 1.9 * len(df.columns)), max(3, 0.48 * len(df) + 1.8)))
    ax.axis("off")
    ax.set_title(title, pad=18)
    labels = [str(column).replace("Q_corr (1/A)", "Q_corr (Å⁻¹)") for column in df.columns]
    table = ax.table(cellText=df.values, colLabels=labels, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    table.auto_set_column_width(col=list(range(len(df.columns))))
    fig.text(0.5, 0.01, "Areas: arb. units × Å⁻¹. Parentheses: s.u. in last digits. [u n/a]: unavailable.  d_A = 100 × (A_NIFTy − A_corr) / A_corr.", ha="center", fontsize=9)
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_peak_regions(measured, reconstructed, selected, xlabel):
    selected = list(selected)
    if not selected:
        raise ValueError("peaks_to_show must contain at least one peak number.")
    fig, axes = plt.subplots(1, len(selected), figsize=(5.5 * len(selected), 4.6), squeeze=False)
    for panel_index, (ax, number) in enumerate(zip(axes[0], selected)):
        if number not in measured:
            plt.close(fig)
            raise ValueError(f"Requested peak {number} is not available.")
        for result, color, label in [(measured[number], "black", "Background-corrected observations"), (reconstructed[number], "#0072B2", "Peak posterior mean")]:
            ax.errorbar(result["x"], result["y"], yerr=result["sigma"], fmt=".", color=color, alpha=0.55, label=label)
            ax.plot(result["x"], result["fit"], color=color)
        ax.set(xlabel=xlabel, ylabel="Intensity (arb. units)")
        ax.text(0.02, 0.96, f"({chr(97 + panel_index)})", transform=ax.transAxes, va="top", fontsize=12, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        ax.tick_params(labelsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.24, wspace=0.32)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, diffraction_type):
    if data_kind == "synchrotron":
        data = load_case_data(case, data_folder_name, data_kind)
    else:
        data = case
    q = np.asarray(data["q"], dtype=float)
    observed = np.asarray(data["measured"], dtype=float)
    reconstructed = np.asarray(data["denoised"], dtype=float)
    measured_error = np.asarray(data["measured_uncertainty"], dtype=float)
    reconstructed_error = data["fitted_uncertainty"]
    if reconstructed_error is not None:
        reconstructed_error = np.asarray(reconstructed_error, dtype=float)
    arrays = [q, observed, reconstructed, measured_error]
    if reconstructed_error is not None:
        arrays.append(reconstructed_error)
    if any(a.ndim != 1 or a.shape != q.shape or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("Data and uncertainties must be finite, matching 1D arrays.")
    if len(q) < 6 or np.any(np.diff(q) <= 0) or np.any(measured_error < 0) or (reconstructed_error is not None and np.any(reconstructed_error < 0)):
        raise ValueError("Require increasing Q and nonnegative standard deviations.")

    xlabel = r"$Q$ ($\mathrm{\AA}^{-1}$)"
    if diffraction_type == "generated":
        wavelength = case.get("wavelength", 3.0)
        centers = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])

        # Angles are used only to evaluate the known background and convert widths.
        two_theta = 2 * np.degrees(np.arcsin(q * wavelength / (4 * np.pi)))
        if "true_background" in case:
            background = np.asarray(case["true_background"], dtype=float)
        else:
            background = 500 * np.exp(-(two_theta / 100)**2) + 50 * np.sin(two_theta / 10) + 500

    elif diffraction_type in ("neutron", "synchrotron"):
        background = np.asarray(data["background"], dtype=float)
        prominence = 0.01 if diffraction_type == "synchrotron" else 0.05
        indices, _ = find_peaks(reconstructed, prominence=prominence * reconstructed.max(), distance=10)
        if diffraction_type == "synchrotron":
            indices = indices[(q[indices] >= 1.9) & (q[indices] <= 8.6)]
        elif diffraction_type == "neutron" and case["label"] == "mcstas":
            indices = indices[(q[indices] >= 1.9) & (q[indices] <= 7.8)]

            if len(indices) != 11:
                raise ValueError(f"Expected 11 silicon peaks in the selected Q range; found {len(indices)}.")

        centers = q[indices]
        window = 0.03 if diffraction_type == "synchrotron" else 0.2
        sigma0 = 0.01
    else:
        raise ValueError(f"Unknown diffraction_type: {diffraction_type}")
    if background.shape != observed.shape or not np.all(np.isfinite(background)):
        raise ValueError("Background must match the measured data grid.")
    if len(centers) == 0:
        raise ValueError(f"No peaks found for {case['label']}.")
    corrected = observed - background
    draws = int(case.get("area_mc_samples", 100))
    if draws < 2:
        raise ValueError("area_mc_samples must be at least 2.")
    rng = np.random.default_rng(case.get("area_mc_seed", 42))
    measured_fits, reconstructed_fits = {}, {}
    for number, center in enumerate(centers, start=1):
        if diffraction_type == "generated":
            theta_peak = np.arcsin(center * wavelength / (4 * np.pi))
            sigma0 = (2 * np.pi / wavelength) * np.cos(theta_peak) * np.pi / 180
            window = 4 * sigma0

        try:
            measured_fits[number] = fit_peak(q, corrected, measured_error, center, window, sigma0, rng, draws)
            reconstructed_fits[number] = fit_peak(q, reconstructed, reconstructed_error, center, window, sigma0, rng, draws)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"{case['label']}, peak {number}: {exc}") from exc

    area_corrected = np.array([r["area"] for r in measured_fits.values()])
    error_corrected = np.array([r["error"] for r in measured_fits.values()])
    area_reconstructed = np.array([r["area"] for r in reconstructed_fits.values()])
    error_reconstructed = np.array([r["error"] for r in reconstructed_fits.values()])
    relative_corrected, relative_error_corrected = relative_percent(area_corrected, error_corrected)
    relative_reconstructed, relative_error_reconstructed = relative_percent(area_reconstructed, error_reconstructed)
    # Preserve full precision in the CSV; format only the publication table.
    difference_pct = np.full_like(area_corrected, np.nan)
    np.divide(100 * (area_reconstructed - area_corrected), area_corrected, out=difference_pct, where=area_corrected > 0)
    if np.any(area_corrected <= error_corrected):
        warnings.warn(f"{case['label']}: at least one corrected area is no larger than its uncertainty; its percentage difference is unstable.")
    fitted_centers = np.array([result["center"] for result in measured_fits.values()])
    reconstructed_centers = np.array([result["center"] for result in reconstructed_fits.values()])
    columns = { 
        "peak_number": list(measured_fits),
        "q_selection_Ainv": centers,
        "q_corrected_fit_Ainv": fitted_centers,
        "q_reconstructed_fit_Ainv": reconstructed_centers,
        "area_corrected": area_corrected,
        "area_corrected_std": error_corrected,
        "area_reconstructed": area_reconstructed,
        "area_reconstructed_std": error_reconstructed,
        "relative_area_corrected_pct": relative_corrected,
        "relative_area_corrected_std_pp": relative_error_corrected,
        "relative_area_reconstructed_pct": relative_reconstructed,
        "relative_area_reconstructed_std_pp": relative_error_reconstructed,
        "area_difference": area_reconstructed - area_corrected,
        "area_difference_pct": difference_pct,
        "relative_area_difference_pp": relative_reconstructed - relative_corrected,
    }
    numeric = pd.DataFrame(columns)
    columns = {
    
        "Q_corr (1/A)": [f"{v:.4f}" for v in fitted_centers],
        "A_corr": [format_uncertainty(v, e) for v, e in zip(area_corrected, error_corrected)],
        "A_NIFTy": [format_uncertainty(v, e) for v, e in zip(area_reconstructed, error_reconstructed)],
        "r_corr (%)": [format_uncertainty(v, e) for v, e in zip(relative_corrected, relative_error_corrected)],
        "r_NIFTy (%)": [format_uncertainty(v, e) for v, e in zip(relative_reconstructed, relative_error_reconstructed)],
        "d_A (%)": [f"{0.0 if abs(v) < 0.005 else v:.2f}" if np.isfinite(v) else "--" for v in difference_pct],
    }
    df_pub = pd.DataFrame(columns)
    if case["label"] == "sa":
        reference = np.asarray(case["fullprof_relative"], dtype=float)
        if reference.shape != (11,) or len(centers) != 11 or not np.all(np.isfinite(reference)) or np.any(reference < 0):
            raise ValueError("FullProf comparison requires 11 finite nonnegative percentages in peak order.")
        if not np.isclose(reference.sum(), 100, atol=0.1, rtol=0):
            raise ValueError("Load FullProf fractions multiplied by 100 in main.py.")
        df_pub["r_FP-bg (%)"] = [f"{v:.4f}" for v in reference]
        numeric["relative_area_fullprof_background_pct"] = reference

    folder = Path(paths.figures) / "peak_area_tables" / diffraction_type
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / f"{case['label']}_peak_areas.png"
    save_table_image(df_pub, image_path, f"{case['label']}: Gaussian peak areas")
    numeric.to_csv(folder / f"{case['label']}_peak_areas.csv", index=False)
    save_latex_table(df_pub, folder / f"{case['label']}_peak_areas.tex")
    df_pub.attrs["table_image"] = str(image_path)
    df_pub.attrs["selected_peak_numbers"] = list(peaks_to_show)
    note = ("Q_corr is the fitted centre of the background-corrected observed peak, in inverse angstroms. "
            "A_corr and A_NIFTy are full Gaussian integrals with respect to Q, excluding the fitted constant baseline. "
            "Their units are arbitrary intensity units times inverse angstroms. Both fits use unweighted least squares. "
            f"Relative areas r = 100 A / sum(A) are normalized separately over the same {len(centers)} peaks. "
            "d_A = 100 (A_NIFTy - A_corr) / A_corr is a signed percentage difference, not an error against ground truth. "
            "Parentheses give standard uncertainties in the last displayed digits. Relative-area uncertainties are in percentage points. "
            f"Area uncertainties use {draws} Gaussian marginal-error perturbations and refitting, conditional on the fixed background. "
            "They omit correlations between bins, uncertainty in the background and cross-covariance between observed and reconstructed areas; they are not full posterior uncertainties. "
            "Normalization uncertainty assumes independent peak areas. No uncertainty on d_A is reported without cross-covariance. "
            "Undefined percentage differences are shown as --; ratios with poorly determined denominators should be interpreted cautiously.")
    if reconstructed_error is None:
        note += " Peak uncertainties are unavailable for this legacy total-signal export: reconstructed area uncertainties and their normalized uncertainties are not reported. [u n/a] marks these table entries. No independence assumption between total signal and background was made."
    if case["label"] == "sa":
        note += " FP-bg gives the supplied relative areas after FullProf background removal in the same 11-peak order. Different reference profile shapes or finite integration windows can cause systematic differences from full Gaussian integrals."
    if diffraction_type == "generated":
        note += " The generated profiles were Gaussian in two-theta; a Gaussian fit in Q is an approximation. Generator areas in degrees must be converted to Q-integrated reference areas before comparison."
    note += f" Selected-peak panels, left to right: {list(peaks_to_show)}. Panel letters replace titles; identify the peaks in the manuscript caption."
    (folder / f"{case['label']}_peak_areas_notes.txt").write_text(note + "\n", encoding="utf-8")
    df_pub.attrs["numeric_results"] = numeric.to_dict(orient="list")
    df_pub.attrs["uncertainty_note"] = note
    fig = plot_peak_regions(measured_fits, reconstructed_fits, peaks_to_show, xlabel)
    return df_pub, fig
































# import math
# from decimal import Decimal, ROUND_HALF_UP
# import numpy as np
# import pandas as pd
# from matplotlib import pyplot as plt
# from scipy.optimize import curve_fit
# from scipy.special import voigt_profile

# from data_io import *
# from helper_functions import *
# from plots import *
# from generate_fake_diffraction_pattern import get_background



# def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, diffraction_type):
    
#     if diffraction_type == "synchrotron":    #Distinction needed to use appropriate peak windows for neutron and synchrotron data
#             #synch
#             window = 0.03
#             sigma0 = 0.01
#             gamma0 = 0.01
            
#     else: 
#         if diffraction_type == "neutron":        
#             window = 0.2
#             sigma0 = 0.01
#             gamma0 = 0.01
#         else:
#             if diffraction_type == "generated":      
#                     window = 2.     
#                     sigma0 = 1.
                
#             else: 
#                 raise ValueError(f"Unknown diffraction_type: {diffraction_type}")    
                
                  
   
#      #load q,intensity, uncertainties, inferences of each sample/case
#     if data_kind == "synchrotron":
#             data = load_case_data(case, data_folder_name, data_kind)
#     else:
#             data = case
    
#     x_measured = np.asarray(data["q"], dtype=float) #reads q and makes sure dtype is float
#     if diffraction_type == "generated":
#         background = get_background()
#         y_measured = np.asarray(data["measured"] - background, dtype=float) #reads measured intensity - backrgound quantity
        
#     if diffraction_type != "generated":
#        uncer_measured = np.asarray(data["measured_uncertainty"], dtype=float) #reads measured uncertainty of each intensity point
#        y_measured = np.asarray(data["measured"] - data["background"], dtype=float) #reads measured intensity - inferred backrgound

#     x_fitted = np.asarray(data["q"], dtype=float) #q
#     y_fitted = np.asarray(data["denoised"], dtype=float) #posterior mean of peak reconstruction
#     uncer_fitted = np.asarray(data["fitted_uncertainty"], dtype=float) #posterior uncertainty of peak reconstruction
#     if diffraction_type != "generated":
#             peak_indices = get_peak_indices( #find peak indices based on fitted data
#                 q=x_fitted,
#                 y=y_fitted,
#                 data_kind=data_kind
#             )
            
#     measured_areas = []
#     measured_sigma_areas = []
#     fitted_areas = []
#     fitted_sigma_areas = []
    
#     fit_params_measured = []
#     fit_params_fitted = []

#     peak_numbers = []
#     peak_centers = []


#     dx_measured = x_measured[1] - x_measured[0]
#     dx_fitted = x_fitted[1] - x_fitted[0]
#     if diffraction_type == "generated":    #
#         generated_peak_centers = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
#         #true_areas = np.asarray([2000, 5000, 1000, 10000, 8000, 500])
#         wl = 3.0
#         tth = 2*np.degrees(np.arcsin(x_measured*wl/(4*np.pi)))   #q to 2theta (degrees)
#         peak_tth = 2*np.degrees(np.arcsin(generated_peak_centers*wl/(4*np.pi)))
#         for i, x_peak in enumerate(peak_tth):

#             try:
#                 #generated/input peak
#                 A_g, popt_g, y_fit_g, x_g = fit_gaussian_peak(
#                     tth,
#                     y_measured,
#                     x_peak,
#                     window,
#                     sigma0
#                 )
#                 #reconstructed peak
#                 A_f, popt_f, y_fit_f, x_f = fit_gaussian_peak(
#                     tth,
#                     y_fitted,
#                     x_peak,
#                     window,
#                     sigma0
#                 )
#                 #select NIFTy uncertainties corresponding to this peak region
#                 mask_f = (tth >= x_peak - window) & (tth <= x_peak + window)
#                 s_f = uncer_fitted[mask_f]

#                 #propagate NIFTy pointwise uncertainties to an area uncertainty
#                 sA_f = area_uncertainty_mc(x_f, y_fit_f, s_f, gaussian_area, popt_f, ([0, x_peak-window/3, -np.inf], [np.inf, x_peak+window/3, np.inf]))
#                 mask = (tth >= x_peak - window) & (tth <= x_peak + window)

#                 measured_areas.append(A_g)
#                 fitted_areas.append(A_f)
#                 fitted_sigma_areas.append(sA_f)

#                 peak_numbers.append(i + 1)
#                 peak_centers.append(popt_g[1])
                
#                 fit_params_measured.append({
#                         "peak_number": i + 1, "x": x_g, "y": y_measured[mask],
#                         "sigma": np.zeros_like(x_g), "fit": y_fit_g, "popt": popt_g
#                     })
#                 fit_params_fitted.append({
#                         "peak_number": i + 1, "x": x_f, "y": y_fitted[mask],
#                         "sigma": s_f, "fit": y_fit_f, "popt": popt_f
#                     })
#                 print(f'generated peak area:', A_g)
#                 print(f'reconstructed peak area:', A_f)
                

#             except (RuntimeError, ValueError):
#                 continue
        
#     else: 
#         for i, p in enumerate(peak_indices): #iterates over all peak indices
#             x_peak = x_measured[p] #extracts peak center

#             mask_m = (x_measured >= x_peak - window) & (x_measured <= x_peak + window) #mask for the measured peak region wih window size
#             mask_f = (x_fitted >= x_peak - window) & (x_fitted <= x_peak + window) #mask for the inferred peak region in the window size

#             x_m = x_measured[mask_m] #extracts the x values of the measured peak region
#             y_m = y_measured[mask_m] #extracts the y values of the measured peak region
#             s_m = uncer_measured[mask_m] #extracts the uncertainty values of the measured peak region

#             x_f = x_fitted[mask_f] #extracts the x values of the inferred peak region
#             y_f = y_fitted[mask_f] #extracts the y values of the inferred peak region
#             s_f = uncer_fitted[mask_f] #extracts the uncertainty values of the inferred peak region

#             if len(x_m) < 5 or len(x_f) < 5: #peaks with less than 5 dp are excluded from further analysis
#                 continue
#             #curve_fit() is used from scipy to fit the voigt_profile() to the peak region
#             #curve_fit() has the following parameters: the function to fit, the x values, the y values, the initial guess for the parameters, and the bounds for the parameters
#             base_m = np.median(y_m) #fit of constant baseline to the measured peak region
#             base_f = np.median(y_f) #fit of constant baseline to the inferred peak region

#             A0_m = max(np.max(y_m) - base_m, 1e-12) #peak amplitude
#             A0_f = max(np.max(y_f) - base_f, 1e-12) 

#             p0_m = [A0_m, x_peak, sigma0, gamma0, base_m] 
#             p0_f = [A0_f, x_peak, sigma0, gamma0, base_f]

#             lb_m = [0.0, x_peak - window / 3, dx_measured * 1e-3, dx_measured * 1e-3, -np.inf] #lowerbounds
#             ub_m = [np.inf, x_peak + window / 3, window, window, np.inf] #upperbounds

#             lb_f = [0.0, x_peak - window / 3, dx_fitted * 1e-3, dx_fitted * 1e-3, -np.inf]
#             ub_f = [np.inf, x_peak + window / 3, window, window, np.inf]
    
#             try: #fitting happen for both measured and inferred peak regions:
#                 popt_m, pcov_m = curve_fit(
#                     voigt,
#                     x_m,
#                     y_m,
#                     p0=p0_m,
#                     bounds=(lb_m, ub_m),
#                     maxfev=50000
#                 )

#                 popt_f, pcov_f = curve_fit(
#                     voigt,
#                     x_f,
#                     y_f,
#                     p0=p0_f,
#                     bounds=(lb_f, ub_f),
#                     maxfev=50000
#                 )
#                 # use parameters of optimization to calculated y values for both measured and inferred peak regions
#                 y_fit_m = voigt(x_m, *popt_m) 
#                 y_fit_f = voigt(x_f, *popt_f)
#                 #Applies the trapezoidal function 
#                 #it takes y (from which subtracts the baseline value (popt[-1]) and x values of the same window to calculate the area under the curve
#             # A_m = np.trapz(y_fit_m - popt_m[-1], x_m) # calculates measured peak area; - popt_m[-1] removes any background residuals if any
#             # A_f = np.trapz(y_fit_f - popt_f[-1], x_f)  # calculates fitted peak area; - popt_f[-1] removes any background residuals if any
            
#                 A_m = popt_m[0]
#                 A_f = popt_f[0]
            
#             #  sA_m = trapezoid_area_uncertainty(x_m, s_m) #propagates uncertainties of each I to calculate the area uncertainty 
#             # sA_f = trapezoid_area_uncertainty(x_f, s_f) 
#                 sA_m = area_uncertainty_mc(
#                     x_m, y_m, s_m, voigt, p0_m, (lb_m, ub_m)
#                 )

#                 sA_f = area_uncertainty_mc(
#                     x_f, y_f, s_f, voigt, p0_f, (lb_f, ub_f)
#                 )
                
#                 measured_areas.append(A_m)
#                 measured_sigma_areas.append(sA_m)
#                 fitted_areas.append(A_f)
#                 fitted_sigma_areas.append(sA_f)

#                 fit_params_measured.append({
#                     "peak_number": i + 1,
#                     "x": x_m,
#                     "y": y_m,
#                     "sigma": s_m,
#                     "fit": y_fit_m,
#                     "popt": popt_m
#                 })

#                 fit_params_fitted.append({
#                     "peak_number": i + 1,
#                     "x": x_f,
#                     "y": y_f,
#                     "sigma": s_f,
#                     "fit": y_fit_f,
#                     "popt": popt_f
#                 })

#                 peak_numbers.append(i + 1)
#                 peak_centers.append(x_peak)

#             except (RuntimeError, ValueError):
#                 continue
#     # print("Detected peaks:", len(peak_indices))
#     # print("Fitted peaks:", [d["peak_number"] for d in fit_params_measured])
#     # print("Requested peaks:", peaks_to_show)
#     measured_areas = np.array(measured_areas)
#     fitted_areas = np.array(fitted_areas)
#     if diffraction_type != "generated":
       
#        measured_sigma_areas = np.array(measured_sigma_areas)
#        measured_rel, measured_rel_sigma = relative_areas_with_uncertainty(
#                 measured_areas,
#                 measured_sigma_areas
#                 )

#     else:
#         if diffraction_type == "generated":
#             measured_rel = relative_areas(measured_areas)
#     fitted_sigma_areas = np.array(fitted_sigma_areas)        
            
#     fitted_rel, fitted_rel_sigma = relative_areas_with_uncertainty(
#         fitted_areas,
#         fitted_sigma_areas
#     )
#     #verify if they all sum up to 100:
#     # print("Sum measured relative intensities:", np.sum(measured_rel)) 
#     # print("Sum reconstructed relative intensities:", np.sum(fitted_rel))
    
    
#     ####------------ Errors quantification ---------####
    
#     pm = r"\pm"
#     sigma = r"\sigma"
#     if diffraction_type == "generated":
#         #true_areas = np.asarray([2000, 5000, 1000, 10000, 8000, 500])
#        # generated_areas = np.asarray(measured_areas)
#         fitted_areas = np.asarray(fitted_areas)
#         fitted_sigma_areas = np.asarray(fitted_sigma_areas)

#         #relative areas

#       #  fitted_rel, fitted_rel_sigma = relative_areas_with_uncertainty(
#        #     fitted_areas,
#      #       fitted_sigma_areas
#       #  )

#         #difference between reconstructed and generated areas
#         delta = fitted_areas - measured_areas

#         #generated areas are treated as exact  so uncertainty comes only from reconstructed areas
#         sigma_delta = fitted_sigma_areas

#         z = delta / sigma_delta
 
#         df_pub = pd.DataFrame({

#             "Peak": [f"${p}$" for p in peak_numbers],

#             "2θ (°)": [
#                 f"${x:.2f}$"
#                 for x in peak_centers
#             ],
#             r"$A_{\mathrm{generated}}$": [
#                 f"${a:.2f}$"
#                 for a in measured_areas
#             ],

#             rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}_A$": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(fitted_areas, fitted_sigma_areas)
#             ],

#             r"$A_{\mathrm{generated}}^{\mathrm{rel}}$ (\%)": [
#                 f"${a:.2f}$"
#                 for a in measured_rel
#             ],

#             rf"$A_{{\mathrm{{rec}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (\%)": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(fitted_rel, fitted_rel_sigma)
#             ],

#             rf"$\Delta A {pm} {sigma}$": [
#                 format_with_uncertainty(d, u)
#                 for d, u in zip(delta, sigma_delta)
#             ],

#             r"$z$": [
#                 f"${x:.2f}$"
#                 for x in z
#             ]
#         })

    
#     else:    
#         delta = fitted_areas - measured_areas #discrepancies between measured and fitted areas
#         sigma_delta = np.sqrt(measured_sigma_areas**2 + fitted_sigma_areas**2) #uncertainty of the discrepancies
#         z = delta / sigma_delta #normalized deviation

#         delta = np.array([  #return just 0.00 if the original result is -0.00
#             abs(v) if f"{v:.2f}" == "-0.00" else v
#             for v in delta
#         ])

    
#         df_pub = pd.DataFrame({
#             "Peak": [f"${p}$" for p in peak_numbers],

#             "q (Å⁻¹)": [
#                 f"${x:.2f}$"
#                 for x in peak_centers
#             ],

#             rf"$A_{{\mathrm{{meas}}}} {pm} {sigma}_A$": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(measured_areas, measured_sigma_areas)
#             ],

#             rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}_A$": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(fitted_areas, fitted_sigma_areas)
#             ],

#             rf"$A_{{\mathrm{{meas}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (%)": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(measured_rel, measured_rel_sigma)
#             ],

#             rf"$A_{{\mathrm{{rec}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (%)": [
#                 format_with_uncertainty(a, u)
#                 for a, u in zip(fitted_rel, fitted_rel_sigma)
#             ],

#             rf"$\Delta A {pm} {sigma}$": [
#                 format_with_uncertainty(d, u)
#                 for d, u in zip(delta, sigma_delta)
#             ],

#             r"$z$": [
#                 f"${x:.2f}$"
#                 for x in z
#             ]
#         })
        
#     if case["label"] == "sa":
#         fullprof_relative = np.asarray(case["fullprof_relative"], dtype=float)

#         if fullprof_relative.shape != (11,) or peak_numbers != list(range(1, 12)):
#             raise ValueError("FullProf comparison requires all 11 silicon peaks in the same order.")

#         df_pub[r"$A_{\mathrm{FullProf}}^{\mathrm{rel}}$ (%)"] = [f"${area:.2f}$" for area in fullprof_relative]         
        
        
#     #Plot        
#     fig = subplots(fit_params_measured, fit_params_fitted, peaks_to_show, gaussian=(diffraction_type == "generated"))
#     return df_pub, fig
