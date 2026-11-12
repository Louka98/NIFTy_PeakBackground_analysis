# Peak areas after subtracting NIFTy or GSAS backgrounds.
from pathlib import Path
import numpy as np
import pandas as pd
from peak_analysis import peak_settings, fit_peak_series, relative_percent, format_uncertainty, save_latex_table, save_table_image, plot_peak_regions


def read_gsas_background_file(filename, q, two_theta, axis="two_theta", skiprows=1, x_column=0, background_column=-1):
    # I check the x values before subtracting anything.
    array = np.loadtxt(filename, skiprows=skiprows, ndmin=2)
    if array.shape[1] < 2:
        raise ValueError(f"{filename}: expected an x column and a background column.")
    if axis not in ("two_theta", "q"):
        raise ValueError("GSAS axis must be 'two_theta' or 'q'.")
    grid = np.asarray(two_theta if axis == "two_theta" else q, dtype=float)
    coordinate = array[:, x_column]
    background = array[:, background_column]
    tolerance = 0.00051 if axis == "two_theta" else 1e-5
    if coordinate.shape != grid.shape or not np.allclose(coordinate, grid, rtol=0, atol=tolerance):
        raise ValueError(f"{filename}: GSAS {axis} grid differs from the input grid. Check axis, column settings and export range; no interpolation was applied.")
    if not np.all(np.isfinite(background)):
        raise ValueError(f"{filename}: background contains nonfinite values.")
    return background


def analyze_background_case(case, output_folder):
    q = np.asarray(case["q"], dtype=float)
    measured = np.asarray(case["measured"], dtype=float)
    peaks = np.asarray(case["denoised"], dtype=float)
    uncertainty = np.asarray(case["measured_uncertainty"], dtype=float)
    nifty_background = np.asarray(case["background"], dtype=float)
    gsas_background = np.asarray(case["gsas_background"], dtype=float)
    arrays = [q, measured, peaks, uncertainty, nifty_background, gsas_background]
    if any(a.ndim != 1 or a.shape != q.shape or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("GSAS comparison requires finite, matching 1D arrays.")
    if len(q) < 6 or np.any(np.diff(q) <= 0) or np.any(uncertainty < 0):
        raise ValueError("Require increasing Q and nonnegative measured uncertainties.")
    # Same measured signal for both, only the background changes.
    nifty_corrected = measured - nifty_background
    gsas_corrected = measured - gsas_background
    centers, windows, widths = peak_settings(
        q, peaks, case["kind"], case,
        corrected=nifty_corrected,
        measured_error=uncertainty,
    )
    # Reuse the Gaussian fitting from peak_analysis, no separate Voigt fit here.
    nifty_fits, gsas_fits = fit_peak_series(q, [nifty_corrected, gsas_corrected], [uncertainty, uncertainty], centers, windows, widths, case)
    area_nifty = np.array([r["area"] for r in nifty_fits.values()])
    area_gsas = np.array([r["area"] for r in gsas_fits.values()])
    error_nifty = np.array([r["error"] for r in nifty_fits.values()])
    error_gsas = np.array([r["error"] for r in gsas_fits.values()])
    relative_nifty, relative_error_nifty = relative_percent(area_nifty, error_nifty)
    relative_gsas, relative_error_gsas = relative_percent(area_gsas, error_gsas)
    # Positive difference means the GSAS-corrected area is larger.
    difference = np.full_like(area_nifty, np.nan)
    np.divide(100 * (area_gsas - area_nifty), area_nifty, out=difference, where=area_nifty > 0)
    columns = {
        "peak_number": list(nifty_fits),
        "q_selection_Ainv": centers,
        "q_nifty_bg_fit_Ainv": [r["center"] for r in nifty_fits.values()],
        "q_gsas_bg_fit_Ainv": [r["center"] for r in gsas_fits.values()],
        "area_nifty_bg": area_nifty,
        "area_nifty_bg_std": error_nifty,
        "area_gsas_bg": area_gsas,
        "area_gsas_bg_std": error_gsas,
        "relative_nifty_bg_pct": relative_nifty,
        "relative_nifty_bg_std_pp": relative_error_nifty,
        "relative_gsas_bg_pct": relative_gsas,
        "relative_gsas_bg_std_pp": relative_error_gsas,
        "area_difference_gsas_minus_nifty": area_gsas - area_nifty,
        "area_difference_pct": difference,
    }
    numeric = pd.DataFrame(columns)
    columns = {
        "Q (1/A)": [f"{v:.4f}" for v in centers],
        "A_NIFTy-bg": [format_uncertainty(a, u) for a, u in zip(area_nifty, error_nifty)],
        "A_GSAS-bg": [format_uncertainty(a, u) for a, u in zip(area_gsas, error_gsas)],
        "r_NIFTy-bg (%)": [format_uncertainty(a, u) for a, u in zip(relative_nifty, relative_error_nifty)],
        "r_GSAS-bg (%)": [format_uncertainty(a, u) for a, u in zip(relative_gsas, relative_error_gsas)],
        "d_GSAS (%)": [f"{0.0 if abs(v) < 0.005 else v:.2f}" if np.isfinite(v) else "--" for v in difference],
    }
    # This table have the formatted numbers for the paper.
    table = pd.DataFrame(columns)
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{case['label']}_peak_areas"
    save_latex_table(table, stem.with_suffix(".tex"))
    save_table_image(table, stem.with_suffix(".png"), f"{case['label']}: background-subtraction comparison")
    numeric.to_csv(stem.with_suffix(".csv"), index=False)
    note = ("Both columns are Gaussian-fit areas of the SAME observations after subtracting the indicated background. "
            "NIFTy-bg is not the reconstructed peak posterior, and GSAS-bg is not a GSAS structural-refinement intensity. "
            "Peak centres are matched between the NIFTy peak posterior and the NIFTy-background-corrected observations for synchrotron data, using the selection and windows from peak_analysis.py. "
            "Q in the table is the selection centre; both fitted centres are in the CSV. Areas are full Gaussian integrals in arbitrary intensity units times inverse angstroms, excluding the fitted constant baseline. "
            f"All {len(centers)} fitted peaks are included in each percentage normalization, irrespective of the subplot selection. "
            "d_GSAS = 100 (A_GSAS-bg - A_NIFTy-bg) / A_NIFTy-bg. "
            "Standard uncertainties use the measured intensity errors and independent-point Gaussian perturbations and refitting, conditional on fixed backgrounds. "
            "Neither background-estimation uncertainty nor cross-bin covariance is propagated. The two area estimates share the observations, so no significance statistic or independent-error uncertainty for their difference is reported. "
            "Parentheses indicate standard uncertainty in the last digits; uncertainties on percentages are in percentage points. "
            f"Selected-peak panels in order: {case['peaks_to_show']}.")
    stem.with_name(stem.name + "_notes.txt").write_text(note + "\n", encoding="utf-8")
    table.attrs["numeric_results"] = numeric.to_dict(orient="list")
    table.attrs["fit_results"] = {"NIFTy-bg": nifty_fits, "GSAS-bg": gsas_fits}
    table.attrs["table_image"] = str(stem.with_suffix(".png"))
    table.attrs["uncertainty_note"] = note
    figure = plot_peak_regions(nifty_fits, gsas_fits, case["peaks_to_show"], r"$Q$ ($\mathrm{\AA}^{-1}$)", labels=("Observations − NIFTy background", "Observations − GSAS-II background"), colors=("#0072B2", "#CC79A7"))
    return table, figure
