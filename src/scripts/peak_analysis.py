from pathlib import Path
import warnings
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d
from data_io import load_case_data
from reference_matching import match_reflections


# Gaussian for neutron and generated data.
def gaussian_profile(x, area, center, sigma, baseline):
    return area * np.exp(-0.5 * ((x - center) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma) + baseline


# Pseudo-Voigt for the synchrotron peaks.
# Area means the full integral, not the height.
def pseudo_voigt_profile(x, area, center, fwhm, eta, baseline):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gamma = fwhm / 2
    gaussian = np.exp(-0.5 * ((x - center) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    lorentzian = gamma / (np.pi * ((x - center)**2 + gamma**2))
    return area * ((1 - eta) * gaussian + eta * lorentzian) + baseline


# Relative peak areas and their errors.
def relative_percent(areas, errors):
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Total fitted area must be positive.")
    relative = areas / total
    variance_other = np.maximum(np.sum(errors**2) - errors**2, 0)
    uncertainty = np.sqrt((1 - relative)**2 * errors**2 + relative**2 * variance_other) / total
    return 100 * relative, 100 * uncertainty


# Peak fit with area uncertainty.
def fit_peak(x, y, uncertainty, center, window, sigma0, rng, draws, profile=gaussian_profile, center_limit=None, fwhm_limit=None):
    # Only points inside the peak window.
    mask = np.abs(x - center) <= window
    xr, yr = x[mask], y[mask]
    sr = None if uncertainty is None else uncertainty[mask]
    if len(xr) < 6:
        raise ValueError(f"Too few points near {center:.5f}.")
    # Background is already removed, so baseline stays zero.
    initial_area = max(yr.max(), 1e-12) * np.sqrt(2 * np.pi) * sigma0
    p0 = [initial_area, center, sigma0]
    lower = [0, center - window / 3, np.min(np.diff(xr)) * 1e-3]
    upper = [np.inf, center + window / 3, window]
    if profile is pseudo_voigt_profile:
        # Keep the centre near the real peak.
        shift = window / 3 if center_limit is None else min(window / 2, center_limit)
        low_width = np.min(np.diff(xr)) * 1e-3
        high_width = window
        if fwhm_limit is not None:
            low_width, high_width = fwhm_limit
        initial_width = np.clip(2 * np.sqrt(2 * np.log(2)) * sigma0, low_width * 1.01, high_width * 0.99)
        p0 = [initial_area, center, initial_width, 0.25]
        lower = [0, center - shift, low_width, 0]
        upper = [np.inf, center + shift, high_width, 1]

    # Same zero baseline for all refits.
    def model(x_values, *parameters):
        return profile(x_values, *parameters, 0.0)

    popt, _ = curve_fit(model, xr, yr, p0=p0, bounds=(lower, upper), maxfev=50000)
    fitted = model(xr, *popt)
    full_params = np.append(popt, 0.0)

    if sr is None:
        return {"area": popt[0], "error": np.nan, "center": popt[1], "x": xr, "y": yr, "sigma": None, "fit": fitted, "params": full_params}

    # Repeat the fit with noise to estimate area errors.
    simulated_areas = []
    for _ in range(draws):
        simulated = fitted + rng.normal(0, sr)
        try:
            params, _ = curve_fit(model, xr, simulated, p0=popt, bounds=(lower, upper), maxfev=50000)
            simulated_areas.append(params[0])
        except (RuntimeError, ValueError):
            continue
    if len(simulated_areas) < max(2, int(np.ceil(0.8 * draws))):
        raise RuntimeError(f"Too many uncertainty-fit failures near {center:.5f}.")
    if len(simulated_areas) != draws:
        warnings.warn(f"Only {len(simulated_areas)}/{draws} uncertainty fits succeeded near {center:.5f}.")
    return {"area": popt[0], "error": np.std(simulated_areas, ddof=1), "center": popt[1], "x": xr, "y": yr, "sigma": sr, "fit": fitted, "params": full_params}


# Numbers for the paper tables.
def format_uncertainty(value, uncertainty):
    # Two significant digits for the uncertainty.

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


# Save a LaTeX table for Overleaf.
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
    # A bit more space makes the table easier to read in the paper.
    alignment = "".join("l" if col in ("hkl candidate", "Phase") else "r" for col in df.columns)
    lines = [
        r"\begingroup",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.20}",
        r"\begin{tabular}{@{}" + alignment + r"@{}}",
        r"\toprule",
        " & ".join(headings[column] for column in df.columns) + r" \\",
        r"\midrule",
    ]

    # Keep all the hkl candidates and separate them clearly.
    def latex_cell(value):
        text = str(value)
        def escape_cell(part):
            return part.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        if "\n" in text:
            parts = [escape_cell(part) for part in text.split("\n")]
            return r"\makecell[tl]{" + r" \\[1.8pt] ".join(parts) + "}"
        return escape_cell(text)

    for i, row in enumerate(df.itertuples(index=False, name=None)):
        lines.append(" & ".join(latex_cell(value) for value in row) + r" \\")
        if i < len(df) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup"])
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    Path(filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


# Plot the selected peaks and fits.
def plot_peak_regions(measured, reconstructed, selected, xlabel, peak_labels=None, labels=("Background-corrected observations", "Peak posterior mean"), colors=("#444444", "#0072B2")):
    selected = list(selected)
    if not selected:
        raise ValueError("peaks_to_show must contain at least one peak number.")

    # Make the panels at the size used in the paper.
    n = len(selected)
    fig, axes = plt.subplots(1, n, figsize=(3.65 * n, 3.25), squeeze=False)
    legend_handles = None

    for ax, number in zip(axes[0], selected):
        if number not in measured:
            plt.close(fig)
            raise ValueError(f"Requested peak {number} is not available.")
        obs = measured[number]
        peak = reconstructed[number]

        points = ax.errorbar(
            obs["x"], obs["y"], yerr=obs["sigma"], fmt=".",
            markersize=3.5, elinewidth=0.8, capsize=0,
            color=colors[0], alpha=0.7, label=labels[0]
        )
        ax.plot(obs["x"], obs["fit"], color=colors[0], linewidth=1.5)
        ax.plot(peak["x"], peak["fit"], color=colors[1], linewidth=1.8, label=labels[1])
        if peak["sigma"] is not None:
            band = ax.fill_between(
                peak["x"], peak["y"] - peak["sigma"],
                peak["y"] + peak["sigma"], color=colors[1],
                alpha=0.2, label="NIFTy peak ± 1 s.u."
            )

        # Keep the hkl labels, but put long ones on a second line.
        title = f"Peak {number}"
        if peak_labels is not None:
            hkl = str(peak_labels[number - 1]).replace("; ", "\n")
            title += f"\n{hkl}"
        ax.set_title(title, fontsize=10, pad=7)
        ax.set_xlabel(xlabel, fontsize=11, labelpad=3)
        ax.set_ylabel("Intensity (arb. units)", fontsize=10, labelpad=3)
        ax.tick_params(axis="both", labelsize=10, pad=2)
        ax.spines[["top", "right"]].set_visible(False)

    # One shared legend, without covering either peak.
    handles, legend_text = axes[0, 0].get_legend_handles_labels()
    by_name = dict(zip(legend_text, handles))
    legend_names = [labels[0], labels[1], "NIFTy peak ± 1 s.u."]
    legend_names = [name for name in legend_names if name in by_name]
    fig.legend([by_name[name] for name in legend_names], legend_names,
               loc="lower center", bbox_to_anchor=(0.5, 0.02),
               ncol=len(legend_names), fontsize=9, frameon=False,
               columnspacing=1.0, handlelength=1.5)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.28, top=0.77, wspace=0.36)
    return fig


# Peak positions and fitting windows.
def peak_settings(q, reconstructed, kind, case, corrected=None, measured_error=None):
    # Match NIFTy maxima with the observed peaks.
    if kind == "generated":
        wavelength = case.get("wavelength", 3.0)
        centers = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        widths = (2 * np.pi / wavelength) * np.cos(np.arcsin(centers * wavelength / (4 * np.pi))) * np.pi / 180
        return centers, 4 * widths, widths
    if kind not in ("synchrotron", "neutron"):
        raise ValueError(f"Unknown diffraction kind: {kind}")
    prominence = 0.01 if kind == "synchrotron" else 0.05
    if kind == "synchrotron":
        step = np.median(np.diff(q))
        # Find peaks after subtracting the NIFTy background.
        observed_smooth = gaussian_filter1d(corrected, 1)
        observed_indices, _ = find_peaks(observed_smooth, prominence=2 * np.median(measured_error), distance=5)
        observed_indices = observed_indices[(q[observed_indices] >= 1.9) & (q[observed_indices] <= 8.6)]

        # Find NIFTy peaks and match the closest ones.
        indices, _ = find_peaks(reconstructed, prominence=prominence * reconstructed.max(), distance=10)
        indices = indices[(q[indices] >= 1.9) & (q[indices] <= 8.6)]
        width_q = peak_widths(reconstructed, indices, rel_height=0.5)[0] * step
        possible = []
        for peak_index, width in zip(indices, width_q):
            for obs_index in observed_indices:
                distance = abs(q[obs_index] - q[peak_index])
                if distance <= max(4 * step, 0.7 * width):
                    possible.append((distance, obs_index, peak_index, width))

        # One match per peak.
        paired, used_obs, used_nifty = [], set(), set()
        for _, obs_index, peak_index, width in sorted(possible):
            if obs_index not in used_obs and peak_index not in used_nifty:
                paired.append((q[obs_index], width))
                used_obs.add(obs_index)
                used_nifty.add(peak_index)
        if len(used_nifty) != len(indices):
            warnings.warn(f"{case['label']}: {len(indices) - len(used_nifty)} NIFTy peak(s) had no observed match.")

        paired.sort()
        centers = np.asarray([v[0] for v in paired], dtype=float)
        widths = np.asarray([v[1] for v in paired], dtype=float)
        if not len(centers):
            raise ValueError(f"No observed and NIFTy peaks matched in {case['label']}.")

        # Window depends on width and nearby peaks.
        gaps = np.full(len(centers), np.inf)
        if len(centers) > 1:
            distances = np.diff(centers)
            gaps[:-1] = np.minimum(gaps[:-1], distances)
            gaps[1:] = np.minimum(gaps[1:], distances)
        windows = np.minimum.reduce((np.full(len(centers), 0.03), 0.42 * gaps, np.maximum(8 * step, 2.5 * widths)))
        return centers, windows, widths

    indices, _ = find_peaks(reconstructed, prominence=prominence * reconstructed.max(), distance=10)
    if case["label"] == "mcstas":
        indices = indices[(q[indices] >= 1.9) & (q[indices] <= 7.8)]
        if len(indices) != 11:
            raise ValueError(f"Expected 11 McStas silicon peaks; found {len(indices)}.")
    if len(indices) == 0:
        raise ValueError(f"No peaks found for {case['label']}.")
    centers = q[indices]
    return centers, np.full(len(centers), 0.2), np.full(len(centers), 0.01)


# Fit the different signals in the same way.
def fit_peak_series(q, signals, uncertainties, centers, windows, widths, case, profile=gaussian_profile):
    # Fit all peaks. peaks_to_show only selects plots.
    draws = int(case.get("area_mc_samples", 100))
    if draws < 2:
        raise ValueError("area_mc_samples must be at least 2.")
    rng = np.random.default_rng(case.get("area_mc_seed", 42))
    results = [{} for signal in signals]
    for number, (center, window, width) in enumerate(zip(centers, windows, widths), start=1):
        for fits, signal, uncertainty in zip(results, signals, uncertainties):
            try:
                fits[number] = fit_peak(q, signal, uncertainty, center, window, width, rng, draws, profile=profile)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{case['label']}, peak {number}: {exc}") from exc
    return results


# I use the NIFTy shape for the observed fit.
# Only the observed area is fitted.
def fit_shared_peak(x, y, uncertainty, center, window, nifty_fit, rng, draws):
    mask = np.abs(x - center) <= window
    xr, yr = x[mask], y[mask]
    sr = None if uncertainty is None else uncertainty[mask]
    _, q0, fwhm, eta, _ = nifty_fit["params"]
    unit_peak = pseudo_voigt_profile(xr, 1, q0, fwhm, eta, 0)
    # Background removed, so fit the area only.
    area = max(0.0, np.dot(unit_peak, yr) / np.dot(unit_peak, unit_peak))
    fitted = area * unit_peak

    error = np.nan
    if sr is not None:
        # Noise refits also use zero baseline.
        areas = []
        for _ in range(draws):
            simulated = fitted + rng.normal(0, sr)
            areas.append(max(0.0, np.dot(unit_peak, simulated) / np.dot(unit_peak, unit_peak)))
        error = np.std(areas, ddof=1)

    return {"area": area, "error": error, "center": q0,
            "x": xr, "y": yr, "sigma": sr, "fit": fitted, "params": [area, q0, fwhm, eta, 0.0]}


# Compare observed and reconstructed peak areas.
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
    if diffraction_type == "generated":
        wavelength = case.get("wavelength", 3.0)
        two_theta = 2 * np.degrees(np.arcsin(q * wavelength / (4 * np.pi)))
        background = np.asarray(case["true_background"], dtype=float) if "true_background" in case else 500 * np.exp(-(two_theta / 100)**2) + 50 * np.sin(two_theta / 10) + 500
    else:
        background = np.asarray(data["background"], dtype=float)
    if background.shape != observed.shape or not np.all(np.isfinite(background)):
        raise ValueError("Background must match the measured data grid.")
    # Subtract background from measured data.
    corrected = observed - background
    centers, windows, widths = peak_settings(q, reconstructed, diffraction_type, case, corrected, measured_error)
    if len(centers) == 0:
        raise ValueError(f"No matched peaks found for {case['label']}.")
    draws = int(case.get("area_mc_samples", 100))
    if draws < 2:
        raise ValueError("area_mc_samples must be at least 2.")
    if diffraction_type == "synchrotron":
        # Fit NIFTy shape first, then observed area.
        rng = np.random.default_rng(case.get("area_mc_seed", 42))
        measured_fits, reconstructed_fits = {}, {}
        step = np.median(np.diff(q))
        for number, (center, window, width) in enumerate(zip(centers, windows, widths), start=1):
            # Limit width so nearby peaks are not included.
            min_fwhm = max(0.6 * width, 0.65 * step)
            max_fwhm = max(1.01 * min_fwhm, min(2.5 * width, 0.75 * window))
            centre_limit = max(4 * step, 0.5 * width)
            reconstructed_fits[number] = fit_peak(
                q, reconstructed, reconstructed_error, center, window,
                width / (2 * np.sqrt(2 * np.log(2))), rng, draws,
                profile=pseudo_voigt_profile,
                center_limit=centre_limit, fwhm_limit=(min_fwhm, max_fwhm)
            )
            measured_fits[number] = fit_shared_peak(
                q, corrected, measured_error, center, window,
                reconstructed_fits[number], rng, draws
            )
    else:
        # Gaussian fitting stays the same for other data.
        measured_fits, reconstructed_fits = fit_peak_series(
            q, [corrected, reconstructed], [measured_error, reconstructed_error],
            centers, windows, widths, case
        )

    area_corrected = np.array([r["area"] for r in measured_fits.values()])
    error_corrected = np.array([r["error"] for r in measured_fits.values()])
    area_reconstructed = np.array([r["area"] for r in reconstructed_fits.values()])
    error_reconstructed = np.array([r["error"] for r in reconstructed_fits.values()])
    relative_corrected, relative_error_corrected = relative_percent(area_corrected, error_corrected)
    relative_reconstructed, relative_error_reconstructed = relative_percent(area_reconstructed, error_reconstructed)
    # Keep exact numbers, round only for the table.
    difference_pct = np.full_like(area_corrected, np.nan)
    np.divide(100 * (area_reconstructed - area_corrected), area_corrected, out=difference_pct, where=area_corrected > 0)
    if np.any(area_corrected <= error_corrected):
        warnings.warn(f"{case['label']}: at least one corrected area is no larger than its uncertainty; its percentage difference is unstable.")
    fitted_centers = np.array([result["center"] for result in measured_fits.values()])
    reconstructed_centers = np.array([result["center"] for result in reconstructed_fits.values()])
    columns = { 
        "peak_number": list(measured_fits),
        "q_selection_Ainv": centers,
        "q_observed_max_Ainv": centers if diffraction_type == "synchrotron" else fitted_centers,
        "fit_half_window_Ainv": windows,
        "q_shared_fit_Ainv": reconstructed_centers if diffraction_type == "synchrotron" else fitted_centers,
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

    # Main area columns for every dataset.
    # No CIF needed for generated data.
    columns = {
        # Use observed Q in the table.
        "Q_obs (1/A)": [f"{v:.4f}" for v in (centers if diffraction_type == "synchrotron" else fitted_centers)],
        "A_obs": [format_uncertainty(v, e) for v, e in zip(area_corrected, error_corrected)],
        "A_NIFTy": [format_uncertainty(v, e) for v, e in zip(area_reconstructed, error_reconstructed)],
        "r_corr (%)": [format_uncertainty(v, e) for v, e in zip(relative_corrected, relative_error_corrected)],
        "r_NIFTy (%)": [format_uncertainty(v, e) for v, e in zip(relative_reconstructed, relative_error_reconstructed)],
        "d_A (%)": [f"{0.0 if abs(v) < 0.005 else v:.2f}" if np.isfinite(v) else "--" for v in difference_pct],
    }
    labels = None
    if diffraction_type == "synchrotron":
        # Keep hkl candidates for synchrotron.
        # Q matching tolerance is not the fit window.
        matches = match_reflections(centers, "synchrotron", np.full(len(centers), 0.02))
        labels = [item["hkl"] for item in matches]
        numeric["phase_candidate"] = [item["phase"] for item in matches]
        numeric["hkl_candidates"] = labels
        numeric["q_reference_Ainv"] = [item["q_ref"] for item in matches]
        numeric["delta_q_Ainv"] = [item["dq"] for item in matches]
        numeric["hkl_match_status"] = [item["status"] for item in matches]
        # Add the hkl column to the table.
        columns = {"hkl candidate": [label.replace("; ", "\n") for label in labels], **columns}
    if case["label"] == "sa" and diffraction_type == "neutron":
        # Silicon CIF for the neutron standard.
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

        # Keep Q differences to check the hkl matches.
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
    # FullProf comparison only for the silicon data.
    if case["label"] == "sa":
        reference = np.asarray(case["fullprof_relative"], dtype=float)
        if reference.shape != (11,) or len(centers) != 11 or not np.all(np.isfinite(reference)) or np.any(reference < 0):
            raise ValueError("FullProf comparison requires 11 finite nonnegative percentages in peak order.")
        if not np.isclose(reference.sum(), 100, atol=0.1, rtol=0):
            raise ValueError("Load FullProf fractions multiplied by 100 in main.py.")
        df_pub["r_FP-bg (%)"] = [f"{v:.4f}" for v in reference]
        numeric["relative_area_fullprof_background_pct"] = reference

    # Output files are saved in main.py.
    fit_name = "shared-shape pseudo-Voigt" if diffraction_type == "synchrotron" else "Gaussian"
    df_pub.attrs["title"] = f"{case['label']}: {fit_name} peak areas"
    df_pub.attrs["selected_peak_numbers"] = list(peaks_to_show)
    df_pub.attrs["peak_annotations"] = (
        [(float(centers[n - 1] if diffraction_type == "synchrotron" else fitted_centers[n - 1]), labels[n - 1]) for n in peaks_to_show]
        if labels is not None else []
    )
    note = ("Q_obs is the matched observed peak maximum for synchrotron data, and the observed fitted centre otherwise, in inverse angstroms. "
            f"A_obs and A_NIFTy are full area-normalized {fit_name} peak integrals with respect to Q, with the local baseline fixed at zero. "
            "Their units are arbitrary intensity units times inverse angstroms. Both fits use unweighted least squares. "
            "For synchrotron I match peaks in the observed and NIFTy signals and fit in adaptive nonoverlapping Q windows. "
            "I fit Q, width and mixing to NIFTy close to the observed maximum, then keep them fixed for the observed area. "
            f"Relative areas r = 100 A / sum(A) are normalized separately over the same {len(centers)} peaks. "
            "d_A = 100 (A_NIFTy - A_obs) / A_obs is a signed percentage difference, not an error against ground truth. "
            "Parentheses give standard uncertainties in the last displayed digits. Relative-area uncertainties are in percentage points. "
            f"Area uncertainties use {draws} Gaussian marginal-error perturbations and refitting, conditional on the fixed background. "
            "They omit correlations between bins, uncertainty in the background and cross-covariance between observed and reconstructed areas; they are not full posterior uncertainties. "
            "For the shared fit I also dont propagate uncertainty in the common peak shape into the observed area. "
            "Normalization uncertainty assumes independent peak areas. No uncertainty on d_A is reported without cross-covariance. "
            "Undefined percentage differences are shown as --; ratios with poorly determined denominators should be interpreted cautiously.")
    if reconstructed_error is None:
        note += " Peak uncertainties are unavailable for this legacy total-signal export: reconstructed area uncertainties and their normalized uncertainties are not reported. [u n/a] marks these table entries. No independence assumption between total signal and background was made."
    if case["label"] == "sa":
        note += " FP-bg gives the supplied relative areas after FullProf background removal in the same 11-peak order. Different reference profile shapes or finite integration windows can cause systematic differences from full Gaussian integrals."
    if diffraction_type == "generated":
        # Generated peaks have no CIF reference.
        note += " The generated Gaussian peaks were defined in two-theta, so fitting them in Q is approximate."
    elif case["label"] == "sa":
        note += (" CIF candidates are based on Q only, not confirmed phase identifications. "
                 "The reference percentages are normalized over the matched reflections. "
                 "Their interpretation depends on the assumed crystallographic intensity model.")
    else:
        # Keep the synchrotron hkl labels as candidates.
        note += (" Synchrotron hkl labels are tentative CIF Q-position candidates for the NaCl, MgCl2 and KCl phases, "
                 "using a 0.02 inverse-angstrom matching tolerance independent of the peak-fitting window. "
                 "Multiple candidates are retained; unmatched peaks are marked. "
                 "These are not confirmed phase assignments, and no CIF intensity is used in the area fits.")
    note += f" Selected-peak panels, left to right: {list(peaks_to_show)}. There are no subplot letters; I can add them later in Overleaf."
    df_pub.attrs["numeric_results"] = numeric.to_dict(orient="list")
    df_pub.attrs["fit_results"] = {"corrected": measured_fits, "reconstructed": reconstructed_fits}
    df_pub.attrs["uncertainty_note"] = note
    fig = plot_peak_regions(measured_fits, reconstructed_fits, peaks_to_show, xlabel, peak_labels=labels)
    return df_pub, fig


# Save a PNG table for quick checking.
def save_table_image(df, filename, title=None):
    # More space for long hkl labels.
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    values = df.astype(str)
    row_lines = [1.25] + [max(1, max(str(v).count("\n") + 1 for v in row)) for row in values.to_numpy()]
    row_heights = np.array([1.25] + [1 + 0.72 * (n - 1) for n in row_lines[1:]], dtype=float)
    row_heights /= row_heights.sum()

    widths = np.ones(len(df.columns))
    if "hkl candidate" in df.columns:
        widths[df.columns.get_loc("hkl candidate")] = 2.35
    widths /= widths.sum()

    fig_width = max(12, 1.55 * len(df.columns) + 2.5)
    fig_height = max(3.6, 0.39 * sum(row_lines) + 0.95)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    table = ax.table(cellText=values.values, colLabels=list(df.columns),
                     cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    for row in range(len(df) + 1):
        for col in range(len(df.columns)):
            cell = table[row, col]
            cell.set_height(float(row_heights[row]))
            cell.set_width(float(widths[col]))
            if row == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#ebeff3")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    if title:
        fig.suptitle(title, fontsize=12, y=0.965)
    fig.subplots_adjust(top=0.92, bottom=0.03, left=0.02, right=0.98)
    fig.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
