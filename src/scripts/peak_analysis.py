from pathlib import Path
import warnings
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from data_io import load_case_data
from reference_matching import match_reflections


# I use a Gaussian to describe each peak, with a constant baseline.
def gaussian_profile(x, area, center, sigma, baseline):
    return area * np.exp(-0.5 * ((x - center) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma) + baseline


# calculating the relative peak areas in percent and propagate thier errors.
def relative_percent(areas, errors):
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Total fitted area must be positive.")
    relative = areas / total
    variance_other = np.maximum(np.sum(errors**2) - errors**2, 0)
    uncertainty = np.sqrt((1 - relative)**2 * errors**2 + relative**2 * variance_other) / total
    return 100 * relative, 100 * uncertainty


# Here I fit one peak and estimate how much its area can change with the noise.
def fit_peak(x, y, uncertainty, center, window, sigma0, rng, draws):
    # I select only the points around this peak, so the other peaks dont affect the fit.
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

    # Here I add random noise several times and fit again, to get the uncertanty on the area.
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


# I format the values and uncertanties for the tables in the paper.
def format_uncertainty(value, uncertainty):
    # I keep two significant digits for the error, otherwise the table have too many numbers.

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


# I write my results as a LaTeX table so it can be included in the manuscript.
def save_latex_table(df, filename):

    headings = {
        'Peak no.': 'Peak no.',
        'Q_obs (1/A)': '$Q_{\\mathrm{obs}}$ (\\AA$^{-1}$)',
        'A_obs': '$A_{\\mathrm{obs}}$',
        'A_NIFTy': '$A_{\\mathrm{NIFTy}}$',
        'r_corr (%)': '$r_{\\mathrm{corr}}$ (\\%)',
        'r_NIFTy (%)': '$r_{\\mathrm{NIFTy}}$ (\\%)',
        'd_A (%)': '$d_A$ (\\%)',
        'Q (1/A)': '$Q$ (\\AA$^{-1}$)',
        'A_NIFTy-bg': '$A_{\\mathrm{NIFTy-bg}}$',
        'A_GSAS-bg': '$A_{\\mathrm{GSAS-bg}}$',
        'r_NIFTy-bg (%)': '$r_{\\mathrm{NIFTy-bg}}$ (\\%)',
        'r_GSAS-bg (%)': '$r_{\\mathrm{GSAS-bg}}$ (\\%)',
        'd_GSAS (%)': '$d_{\\mathrm{GSAS}}$ (\\%)',
        'r_FP-bg (%)': '$r_{\\mathrm{FP-bg}}$ (\\%)',
        'Phase': 'Phase',
        'hkl candidate': '$hkl$ candidate',
        'Q_CIF (1/A)': '$Q_{\\mathrm{CIF}}$ (\\AA$^{-1}$)',
        'dQ (1/A)': '$\\Delta Q$ (\\AA$^{-1}$)',
        'r_NIFTy* (%)': '$r_{\\mathrm{NIFTy}}^{*}$ (\\%)',
        'r_CIF* (%)': '$r_{\\mathrm{CIF}}^{*}$ (\\%)',
        'd_NIFTy-CIF* (pp)': '$\\Delta r_{\\mathrm{NIFTy-CIF}}^{*}$ (pp)',
    }
    lines = [r"\begin{tabular}{" + "r" * len(df.columns) + "}", r"\hline", " & ".join(headings[column] for column in df.columns) + r" \\", r"\hline"]
    # I put long hkl candidates on seperate lines, so the table dont overlap.
    def latex_cell(value):
        text = str(value)
        if "\n" in text:
            parts = [line.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_") for line in text.split("\n")]
            return r"\shortstack[l]{" + r" \\ ".join(parts) + "}"
        return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    lines.extend(" & ".join(latex_cell(value) for value in row) + r" \\" for row in df.itertuples(index=False, name=None))
    lines.extend([r"\hline", r"\end{tabular}"])
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    Path(filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


# I plot the selected peak regions to check how the fitted curves looks.
def plot_peak_regions(measured, reconstructed, selected, xlabel, peak_labels=None, labels=("Background-corrected observations", "Peak posterior mean"), colors=("#444444", "#0072B2")):
    selected = list(selected)
    if not selected:
        raise ValueError("peaks_to_show must contain at least one peak number.")
    fig, axes = plt.subplots(1, len(selected), figsize=(5.5 * len(selected), 4.6), squeeze=False)
    for panel_index, (ax, number) in enumerate(zip(axes[0], selected)):
        if number not in measured:
            plt.close(fig)
            raise ValueError(f"Requested peak {number} is not available.")
        # I show measured error bars and NIFTy posterior band in each peak panel.
        obs = measured[number]
        peak = reconstructed[number]
        ax.errorbar(obs["x"], obs["y"], yerr=obs["sigma"], fmt=".",
                    color=colors[0], alpha=0.55, label=labels[0])
        ax.plot(obs["x"], obs["fit"], color=colors[0])
        ax.plot(peak["x"], peak["y"], ".", color=colors[1], alpha=0.55)
        ax.plot(peak["x"], peak["fit"], color=colors[1], label=labels[1])
        if peak["sigma"] is not None:
            ax.fill_between(peak["x"], peak["y"] - peak["sigma"],
                            peak["y"] + peak["sigma"], color=colors[1],
                            alpha=0.22, label="NIFTy peak ± 1 s.u.")
        # I dont add (a) and (b), I can add these later in Overleaf.
        # I keep the peak number, and only add a CIF hkl for the standard silicon.
        title = f"Peak {number}"
        if peak_labels is not None:
            title += f": {peak_labels[number - 1]}"
        ax.set_title(title, fontsize=10)
        ax.set(xlabel=xlabel, ylabel="Intensity (arb. units)")
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        ax.tick_params(labelsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.24, wspace=0.32)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


# I choose peak positions and fitting windows depending on the diffraction data.
def peak_settings(q, reconstructed, kind, case):
    # I use same centres and windows for both methods so the comparaison is fair.
    if kind == "generated":
        wavelength = case.get("wavelength", 3.0)
        centers = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        widths = (2 * np.pi / wavelength) * np.cos(np.arcsin(centers * wavelength / (4 * np.pi))) * np.pi / 180
        return centers, 4 * widths, widths
    if kind not in ("synchrotron", "neutron"):
        raise ValueError(f"Unknown diffraction kind: {kind}")
    prominence = 0.01 if kind == "synchrotron" else 0.05
    indices, _ = find_peaks(reconstructed, prominence=prominence * reconstructed.max(), distance=10)
    if kind == "synchrotron":
        indices = indices[(q[indices] >= 1.9) & (q[indices] <= 8.6)]
    elif case["label"] == "mcstas":
        indices = indices[(q[indices] >= 1.9) & (q[indices] <= 7.8)]
        if len(indices) != 11:
            raise ValueError(f"Expected 11 McStas silicon peaks; found {len(indices)}.")
    if len(indices) == 0:
        raise ValueError(f"No peaks found for {case['label']}.")
    centers = q[indices]
    window = 0.03 if kind == "synchrotron" else 0.2
    return centers, np.full(len(centers), window), np.full(len(centers), 0.01)


# Here I apply the same fitting to several signals for the comparison.
def fit_peak_series(q, signals, uncertainties, centers, windows, widths, case):
    # I fit all the peaks here, peaks_to_show is only for choosing which ones I plot.
    draws = int(case.get("area_mc_samples", 100))
    if draws < 2:
        raise ValueError("area_mc_samples must be at least 2.")
    rng = np.random.default_rng(case.get("area_mc_seed", 42))
    results = [{} for signal in signals]
    for number, (center, window, width) in enumerate(zip(centers, windows, widths), start=1):
        for fits, signal, uncertainty in zip(results, signals, uncertainties):
            try:
                fits[number] = fit_peak(q, signal, uncertainty, center, window, width, rng, draws)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{case['label']}, peak {number}: {exc}") from exc
    return results


# I compare the measured and reconstructed peaks and calculate the areas.
def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, diffraction_type):
    if data_kind == "synchrotron" and "q" not in case:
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
    centers, windows, widths = peak_settings(q, reconstructed, diffraction_type, case)
    if diffraction_type == "generated":
        wavelength = case.get("wavelength", 3.0)
        two_theta = 2 * np.degrees(np.arcsin(q * wavelength / (4 * np.pi)))
        background = np.asarray(case["true_background"], dtype=float) if "true_background" in case else 500 * np.exp(-(two_theta / 100)**2) + 50 * np.sin(two_theta / 10) + 500
    else:
        background = np.asarray(data["background"], dtype=float)
    if background.shape != observed.shape or not np.all(np.isfinite(background)):
        raise ValueError("Background must match the measured data grid.")
    if len(centers) == 0:
        raise ValueError(f"No peaks found for {case['label']}.")
    # I remove background from measured data here, not from the peak model itself.
    corrected = observed - background
    draws = int(case.get("area_mc_samples", 100))
    if draws < 2:
        raise ValueError("area_mc_samples must be at least 2.")
    fits = fit_peak_series(q, [corrected, reconstructed], [measured_error, reconstructed_error], centers, windows, widths, case)
    measured_fits, reconstructed_fits = fits

    area_corrected = np.array([r["area"] for r in measured_fits.values()])
    error_corrected = np.array([r["error"] for r in measured_fits.values()])
    area_reconstructed = np.array([r["area"] for r in reconstructed_fits.values()])
    error_reconstructed = np.array([r["error"] for r in reconstructed_fits.values()])
    relative_corrected, relative_error_corrected = relative_percent(area_corrected, error_corrected)
    relative_reconstructed, relative_error_reconstructed = relative_percent(area_reconstructed, error_reconstructed)
    # I keep full values in numeric_results, and round only what is shown in the table.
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

    # I keep the main measured and NIFTy areas for every data set.
    # For my fake data I dont use a CIF, becuase there is no crystal structure.
    columns = {
        "Q_obs (1/A)": [f"{v:.4f}" for v in fitted_centers],
        "A_obs": [format_uncertainty(v, e) for v, e in zip(area_corrected, error_corrected)],
        "A_NIFTy": [format_uncertainty(v, e) for v, e in zip(area_reconstructed, error_reconstructed)],
        "r_corr (%)": [format_uncertainty(v, e) for v, e in zip(relative_corrected, relative_error_corrected)],
        "r_NIFTy (%)": [format_uncertainty(v, e) for v, e in zip(relative_reconstructed, relative_error_reconstructed)],
        "d_A (%)": [f"{0.0 if abs(v) < 0.005 else v:.2f}" if np.isfinite(v) else "--" for v in difference_pct],
    }
    labels = None
    if case["label"] == "sa" and diffraction_type == "neutron":
        # I only use my CIF reference for the standard silicon sample now.
        matches = match_reflections(fitted_centers, diffraction_type, windows)
        labels = [item["hkl"] for item in matches]
        ref_area = np.array([item["area_ref"] for item in matches], dtype=float)
        valid = np.isfinite(ref_area)
        ref_pct = np.full(len(centers), np.nan)
        corrected_pct = np.full(len(centers), np.nan)
        nifty_pct = np.full(len(centers), np.nan)
        if valid.any() and ref_area[valid].sum() > 0:
            ref_pct[valid] = 100 * ref_area[valid] / ref_area[valid].sum()
            corrected_pct[valid] = 100 * area_corrected[valid] / area_corrected[valid].sum()
            nifty_pct[valid] = 100 * area_reconstructed[valid] / area_reconstructed[valid].sum()

        # I keep the Q differences in the CSV too, for checking which hkl is close.
        numeric["phase_candidate"] = [item["phase"] for item in matches]
        numeric["hkl_candidates"] = labels
        numeric["q_reference_Ainv"] = [item["q_ref"] for item in matches]
        numeric["delta_q_Ainv"] = [item["dq"] for item in matches]
        numeric["reference_area_pct_matched"] = ref_pct
        numeric["corrected_area_pct_matched"] = corrected_pct
        numeric["nifty_area_pct_matched"] = nifty_pct
        numeric["nifty_minus_reference_pp"] = nifty_pct - ref_pct
        numeric["corrected_minus_reference_pp"] = corrected_pct - ref_pct
        columns = {
            "Phase": [item["phase"] for item in matches],
            "hkl candidate": [label.replace("; ", "\n") for label in labels],
            "Q_CIF (1/A)": [f"{v:.4f}" if np.isfinite(v) else "--" for v in numeric["q_reference_Ainv"]],
            "dQ (1/A)": [f"{v:+.4f}" if np.isfinite(v) else "--" for v in numeric["delta_q_Ainv"]],
            **columns,
            "r_CIF* (%)": [f"{v:.2f}" if np.isfinite(v) else "--" for v in ref_pct],
            "r_NIFTy* (%)": [f"{v:.2f}" if np.isfinite(v) else "--" for v in nifty_pct],
            "d_NIFTy-CIF* (pp)": [f"{v:+.2f}" if np.isfinite(v) else "--" for v in nifty_pct - ref_pct],
        }
    df_pub = pd.DataFrame(columns)
    # I use FullProf only for comparing the Anatoliy silicon results, not for the other cases.
    if case["label"] == "sa":
        reference = np.asarray(case["fullprof_relative"], dtype=float)
        if reference.shape != (11,) or len(centers) != 11 or not np.all(np.isfinite(reference)) or np.any(reference < 0):
            raise ValueError("FullProf comparison requires 11 finite nonnegative percentages in peak order.")
        if not np.isclose(reference.sum(), 100, atol=0.1, rtol=0):
            raise ValueError("Load FullProf fractions multiplied by 100 in main.py.")
        df_pub["r_FP-bg (%)"] = [f"{v:.4f}" for v in reference]
        numeric["relative_area_fullprof_background_pct"] = reference

    # This function dont save the outputs, I do that in main.py after the analysis.
    df_pub.attrs["title"] = f"{case['label']}: Gaussian peak areas"
    df_pub.attrs["selected_peak_numbers"] = list(peaks_to_show)
    df_pub.attrs["peak_annotations"] = (
        [(float(fitted_centers[n - 1]), labels[n - 1]) for n in peaks_to_show]
        if labels is not None else []
    )
    note = ("Q_obs is the fitted centre of the background-corrected observed peak, in inverse angstroms. "
            "A_obs and A_NIFTy are full Gaussian integrals with respect to Q, excluding the fitted constant baseline. "
            "Their units are arbitrary intensity units times inverse angstroms. Both fits use unweighted least squares. "
            f"Relative areas r = 100 A / sum(A) are normalized separately over the same {len(centers)} peaks. "
            "d_A = 100 (A_NIFTy - A_obs) / A_obs is a signed percentage difference, not an error against ground truth. "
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
        # I dont use CIF for the generated peaks, as there is no crystal here.
        note += " The generated Gaussian peaks were defined in two-theta, so fitting them in Q is approximate."
    elif case["label"] == "sa":
        note += (" CIF candidates are based on Q only, not confirmed phase identifications. "
                 "The reference percentages are normalized over the matched reflections. "
                 "Their interpretation depends on the assumed crystallographic intensity model.")
    else:
        # I keep one observed Q and dont add CIF comparison for the other patterns.
        note += " No CIF peak assignments or theoretical intensity comparisons are used here."
    note += f" Selected-peak panels, left to right: {list(peaks_to_show)}. There are no subplot letters; I can add them later in Overleaf."
    df_pub.attrs["numeric_results"] = numeric.to_dict(orient="list")
    df_pub.attrs["fit_results"] = {"corrected": measured_fits, "reconstructed": reconstructed_fits}
    df_pub.attrs["uncertainty_note"] = note
    fig = plot_peak_regions(measured_fits, reconstructed_fits, peaks_to_show, xlabel, peak_labels=labels)
    return df_pub, fig


# I save the table also as a PNG image, this is useful for checking it quickly.
def save_table_image(df, filename, title=None):
    """Save a pandas table as a PNG image."""
    from matplotlib import pyplot as plt

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig_width = max(12, 1.6 * len(df.columns) + 3)
    lines_per_row = max(str(value).count("\n") + 1 for value in df.astype(str).to_numpy().ravel())
    fig_height = max(3, 0.45 * (len(df) + 2) + 0.20 * len(df) * (lines_per_row - 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13, pad=16)
    table = ax.table(
        cellText=df.astype(str).values,
        colLabels=[str(col) for col in df.columns],
        loc="center",
        cellLoc="center",
    )
    # I give the hkl column some more space for the long reflection names.
    if "hkl candidate" in df.columns:
        index = df.columns.get_loc("hkl candidate")
        widths = [2.3 if i == index else 1.0 for i in range(len(df.columns))]
        widths = np.array(widths) / sum(widths)
        for (row, col), cell in table.get_celld().items():
            cell.set_width(float(widths[col]))
            if row:
                cell.set_height(cell.get_height() * max(1, str(df.iloc[row - 1, col]).count("\n") + 1) * 1.1)
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
