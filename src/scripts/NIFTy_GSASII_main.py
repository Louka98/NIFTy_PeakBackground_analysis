# Compare the two background methods using the same measured patterns.
import numpy as np
import paths
from data_io import load_case_data, unzipp_synchrotron
from main import load_inference, synchrotron_cases, synchrotron_data_folder
from plots import make_plot, make_background_comparison_figure, show_analysis_outputs
from NIFTy_GSASII_analysis import read_gsas_background_file, analyze_background_case

# These are the GSAS files from Zenodo, with the same names as in the yml.
GSAS_FILES = {
    "1090": "bckg1090.txt",
    "2080": "bckg2080.txt",
    "5050": "bckg5050.txt",
    "8020": "bckg8020.txt",
    "s": "gsas_augmented_silicon.txt",
    "sa": "gsas_strandard_silicon.txt",
}
# GSAS columns: x, y_obs, weight, y_calc, y_bkg. I skip the header.
GSAS_AXIS = "two_theta"
GSAS_SKIPROWS = 1
GSAS_X_COLUMN = 0
GSAS_BACKGROUND_COLUMN = -1


def main():
    data_folder = paths.data
    unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)
    datasets = []
    for case in synchrotron_cases:
        data = load_case_data(case, synchrotron_data_folder, "synchrotron")
        original = np.loadtxt(data_folder / synchrotron_data_folder / case["measured_file"], ndmin=2)
        datasets.append({**data, **case, "kind": "synchrotron", "two_theta": original[:, 0]})
    data_sa = load_inference("Silicon_Anatoliy.npz", "SiliconStandard.dat", 1.5485)
    data_s = load_inference("augmented_silicon.npz", "augmented_silicon.dat", 1.5485)
    datasets.extend([{**data_sa, "label": "sa", "kind": "neutron", "peaks_to_show": [1, 11]}, {**data_s, "label": "s", "kind": "neutron", "peaks_to_show": [2, 5]}])
    # One table and set of figures for each diffraction pattern.
    results = {}
    for case in datasets:
        case["gsas_background"] = read_gsas_background_file(data_folder / GSAS_FILES[case["label"]], case["q"], case["two_theta"], axis=GSAS_AXIS, skiprows=GSAS_SKIPROWS, x_column=GSAS_X_COLUMN, background_column=GSAS_BACKGROUND_COLUMN)
        folder = paths.figures / f"{case['kind']}_NIFTy_GSASII"
        full_figure = make_plot(label=case["label"], q=case["q"], measured=case["measured"], denoised=case["denoised"], uncertainty=case["fitted_uncertainty"], background=case["background"], output_folder=folder, background_uncertainty=case.get("background_uncertainty"), total_uncertainty=case.get("total_uncertainty"), gsas_background=case["gsas_background"])
        table, peak_figure = analyze_background_case(case, folder)
        peak_figure.savefig(folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)
        show_analysis_outputs(table, full_figure, peak_figure)
        results[case["label"]] = {"table": table, "full_figure": full_figure, "peak_figure": peak_figure, "fits": table.attrs["fit_results"]}
    background_figure = make_background_comparison_figure(datasets, paths.figures / "gsas_neutron_synchrotron")
    # For now I only have these six GSAS background files.
    return results, background_figure


if __name__ == "__main__":
    results, background_comparison_fig = main()
