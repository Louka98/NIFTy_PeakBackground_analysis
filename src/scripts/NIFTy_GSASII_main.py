import numpy as np
from matplotlib import pyplot as plt
import paths
from data_io import load_case_data, unzipp_synchrotron
from main import load_inference, synchrotron_cases, synchrotron_data_folder
from plots import make_gsas_comparison_plot, show_analysis_outputs
from NIFTy_GSASII_analysis import read_gsas_background_file, analyze_background_case


GSAS_FILES = { #preparing names of files that will be downloaded from Zenodo
    "1090": "bckg1090.txt",
    "2080": "bckg2080.txt",
    "5050": "bckg5050.txt",
    "8020": "bckg8020.txt",
    "s": "gsas_augmented_silicon.txt",
    "sa": "gsas_strandard_silicon.txt",
}
GSAS_AXIS = "two_theta"
GSAS_SKIPROWS = 1
GSAS_X_COLUMN = 0
GSAS_BACKGROUND_COLUMN_SYNCH = -1
GSAS_BACKGROUND_COLUMN_NEUTRON = 1
NEUTRON_WAVELENGTH = 1.5485


def main():
    folder = paths.data
    unzipp_synchrotron(folder / "synchrotron_results.zip", folder)
    datasets = []

    # First the 4 synchrotron datasets
    for case in synchrotron_cases:
        data = load_case_data(case, synchrotron_data_folder, "synchrotron")
        original = np.loadtxt(folder / synchrotron_data_folder / case["measured_file"], ndmin=2)
        datasets.append({**data, **case, "kind": "synchrotron", "two_theta": original[:, 0]})

    # 2 neutron silicon patterns are compared here
    for label, npz_file, measured_file, peaks in [
        ("sa", "Silicon_anatoliy.npz", "SiliconStandard.dat", [1, 11]), ("s", "Silicon_augmented.npz", "augmented_silicon.dat", [2, 5])]:
        data = load_inference(npz_file, measured_file, NEUTRON_WAVELENGTH) #read all infered peaks, background, uncertainties from the npz file for further processing
        #print(data)
        two_theta = 2 * np.degrees(np.arcsin(data["q"] * NEUTRON_WAVELENGTH / (4 * np.pi))) #convert q to two_theta for GSAS comparison
        datasets.append({**data, "label": label, "kind": "neutron",
                         "peaks_to_show": peaks, "two_theta": two_theta})

    results, comparison_figures = {}, {}
    for case in datasets:
        neutron = case["kind"] == "neutron"
        case["gsas_background"] = read_gsas_background_file(
            folder / GSAS_FILES[case["label"]], case["q"], case["two_theta"],
            axis=GSAS_AXIS, skiprows=GSAS_SKIPROWS, x_column=GSAS_X_COLUMN, background_column=GSAS_BACKGROUND_COLUMN_NEUTRON if neutron else GSAS_BACKGROUND_COLUMN_SYNCH,
        )

        output = paths.figures / f"{case['kind']}_NIFTy_GSASII" #path to output folder
        #output.mkdir(parents=True, exist_ok=True)  #folder should exist
        background_fig, corrected_fig = make_gsas_comparison_plot(case, output)
        table, peak_fig = analyze_background_case(case, output)
        plt.close(peak_fig)
        show_analysis_outputs(table, background_fig)

        results[case["label"]] = {
            "table": table,
            "background_figure": background_fig,
            "corrected_figure": corrected_fig,
            "fits": table.attrs["fit_results"],
        }
        comparison_figures[case["label"]] = (background_fig, corrected_fig)

    return results, comparison_figures


if __name__ == "__main__":
    results, comparison_figures = main()
