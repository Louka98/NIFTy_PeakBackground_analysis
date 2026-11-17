from pathlib import Path
import numpy as np
import pandas as pd
from reference_matching import match_reflections
from peak_analysis import peak_settings, fit_peak_series, relative_percent, format_uncertainty, save_latex_table, save_table_image, plot_peak_regions


# First read the background GSAS exported
def read_gsas_background_file(filename, q, two_theta, axis="two_theta", skiprows=1, x_column=0, background_column=-1):
    
    array = np.loadtxt(filename, skiprows=skiprows, ndmin=2)
    grid = np.asarray(two_theta if axis == "two_theta" else q, dtype=float)
    coordinate = array[:, x_column] #reading x coordinate from the GSAS exported file
    background = array[:, background_column] #reading bckg
    tolerance = 0.00051 if axis == "two_theta" else 1e-5
    if coordinate.shape != grid.shape or not np.allclose(coordinate, grid, rtol=0, atol=tolerance): #comparing original x axis with the one from GSAS
        raise ValueError(f"{filename}: Grid differs from the input grid.")
    if not np.all(np.isfinite(background)):
        raise ValueError(f"{filename}: Background contains infinite values.")
    return background


# Compare peak areas after subtracting each background.
def analyze_background_case(case, output_folder):
    
    q = np.asarray(case["q"], dtype=float) 
    
    measured = np.asarray(case["measured"], dtype=float)
    peaks = np.asarray(case["denoised"], dtype=float)
    uncertainty = np.asarray(case["measured_uncertainty"], dtype=float)
    nifty_background = np.asarray(case["background"], dtype=float)
    gsas_background = np.asarray(case["gsas_background"], dtype=float)
    # The measured pattern stays the same, only background changes.
    nifty_corrected = measured - nifty_background #gets original peaks without niftys bckg
    gsas_corrected = measured - gsas_background #gets original peaks without gsas bckg
    centers, windows, widths = peak_settings(q, peaks, case["kind"], case, corrected=nifty_corrected, measured_error=uncertainty)   #fits peaks and returns peak parameters
    # Both signals use the Gaussian fit here.
    nifty_fits, gsas_fits = fit_peak_series(q, [nifty_corrected, gsas_corrected], [uncertainty, uncertainty], centers, windows, widths, case) #use returned postions to fit peaks in gsas based pattern
    area_nifty = np.array([r["area"] for r in nifty_fits.values()]) #collects areas etc
    area_gsas = np.array([r["area"] for r in gsas_fits.values()])
    error_nifty = np.array([r["error"] for r in nifty_fits.values()])
    error_gsas = np.array([r["error"] for r in gsas_fits.values()])
    relative_nifty, relative_error_nifty = relative_percent(area_nifty, error_nifty)
    relative_gsas, relative_error_gsas = relative_percent(area_gsas, error_gsas)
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
    numeric = pd.DataFrame(columns) #create a dataframe with the collected resuls (areas)
    columns = {
        "Q (1/A)": [f"{v:.4f}" for v in centers],
        "A_NIFTy-bg": [format_uncertainty(a, u) for a, u in zip(area_nifty, error_nifty)],
        "A_GSAS-bg": [format_uncertainty(a, u) for a, u in zip(area_gsas, error_gsas)],
        "r_NIFTy-bg (%)": [format_uncertainty(a, u) for a, u in zip(relative_nifty, relative_error_nifty)],
        "r_GSAS-bg (%)": [format_uncertainty(a, u) for a, u in zip(relative_gsas, relative_error_gsas)],
        "d_GSAS (%)": [f"{0.0 if abs(v) < 0.005 else v:.2f}" if np.isfinite(v) else "--" for v in difference],
    }
    labels = None
    if case["kind"] == "neutron": #adds a columns for hkl peak candidates to the final comparison table
        # Add hkl for the silicon patterns too.
        matches = match_reflections(centers, "neutron", windows)
        labels = [item["hkl"] for item in matches]
        columns = {"hkl candidate": [label.replace("; ", "\n") for label in labels], **columns}
        numeric["hkl_candidates"] = labels
        numeric["q_reference_Ainv"] = [item["q_ref"] for item in matches]
        numeric["delta_q_Ainv"] = [item["dq"] for item in matches]
    table = pd.DataFrame(columns)
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{case['label']}_peak_areas"
    save_latex_table(table, stem.with_suffix(".tex"))
    save_table_image(table, stem.with_suffix(".png"), f"{case['label']}: background-subtraction comparison")
    numeric.to_csv(stem.with_suffix(".csv"), index=False)
    table.attrs["numeric_results"] = numeric.to_dict(orient="list")
    table.attrs["fit_results"] = {"NIFTy-bg": nifty_fits, "GSAS-bg": gsas_fits}
    table.attrs["table_image"] = str(stem.with_suffix(".png"))
    figure = plot_peak_regions(nifty_fits, gsas_fits, case["peaks_to_show"], r"$Q$ ($\mathrm{\AA}^{-1}$)", peak_labels=labels, labels=("Observations − NIFTy background", "Observations − GSAS-II background"), colors=("#0072B2", "#CC79A7"))
    return table, figure
