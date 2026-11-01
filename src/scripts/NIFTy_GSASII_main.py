# Compare the two background methods using the same measured patterns.
import numpy as np
import paths
from data_io import load_case_data, unzipp_synchrotron
from main import load_inference, synchrotron_cases, synchrotron_data_folder
from plots import make_gsas_comparison_plot, make_background_comparison_figure, show_analysis_outputs
from NIFTy_GSASII_analysis import read_gsas_background_file, analyze_background_case

# These are the GSAS files from Zenodo, with the same names as in the yml.
GSAS_FILES_S = {
    "1090": "bckg1090.txt",
    "2080": "bckg2080.txt",
    "5050": "bckg5050.txt",
    "8020": "bckg8020.txt",
}
GSAS_FILES_N = {
    "s": "gsas_augmented_silicon.txt",
    "sa": "gsas_strandard_silicon.txt",
}
GSAS_FILES = {**GSAS_FILES_S, **GSAS_FILES_N}

# GSAS columns: x, y_obs, weight, y_calc, y_bkg. I skip the header.
# The background column is not the same in neutron and synchrotron files.
GSAS_AXIS = "two_theta"
GSAS_SKIPROWS = 1
GSAS_X_COLUMN = 0
GSAS_BACKGROUND_COLUMN_SYNCH = -1
GSAS_BACKGROUND_COLUMN_NEUTRON = 1  
NEUTRON_WAVELENGTH = 1.5485


def main():
    data_folder = paths.data
    unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)
    datasets = []

    for case in synchrotron_cases:
        data = load_case_data(case, synchrotron_data_folder, "synchrotron")
        original = np.loadtxt(data_folder / synchrotron_data_folder / case["measured_file"], ndmin=2)
        datasets.append({**data, **case, "kind": "synchrotron", "two_theta": original[:, 0]})

    data_sa = load_inference("Silicon_anatoliy.npz", "SiliconStandard.dat", NEUTRON_WAVELENGTH)
    data_s = load_inference("Silicon_augmented.npz", "augmented_silicon.dat", NEUTRON_WAVELENGTH)
    for data, label, peaks in [(data_sa, "sa", [1, 11]), (data_s, "s", [2, 5])]:
        # neutron data has only q, so we get 2theta back from q (needed to read the GSAS file)
        two_theta = 2 * np.degrees(np.arcsin(data["q"] * NEUTRON_WAVELENGTH / (4 * np.pi)))
        datasets.append({**data, "label": label, "kind": "neutron", "peaks_to_show": peaks, "two_theta": two_theta})

    # One table and set of figures for each diffraction pattern.
    results = {}
    for case in datasets:
        is_neutron = case["kind"] == "neutron"
        case["gsas_background"] = read_gsas_background_file(
            data_folder / GSAS_FILES[case["label"]],
            case["q"],
            case["two_theta"],
            axis=GSAS_AXIS,
            skiprows=GSAS_SKIPROWS,
            x_column=GSAS_X_COLUMN,
            background_column=GSAS_BACKGROUND_COLUMN_NEUTRON if is_neutron else GSAS_BACKGROUND_COLUMN_SYNCH,
        )
        folder = paths.figures / f"{case['kind']}_NIFTy_GSASII"
        folder.mkdir(parents=True, exist_ok=True)
        full_figure = make_gsas_comparison_plot(case, folder)
        table, peak_figure = analyze_background_case(case, folder)
        peak_figure.savefig(folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)
        show_analysis_outputs(table, full_figure, peak_figure)
        results[case["label"]] = {"table": table, "full_figure": full_figure, "peak_figure": peak_figure,
                                  "fits": table.attrs["fit_results"]}

    # For now I only have these six GSAS background files.
    background_figure = make_background_comparison_figure(datasets, paths.figures / "gsas_neutron_synchrotron")
    return results, background_figure


if __name__ == "__main__":
    results, background_comparison_fig = main()