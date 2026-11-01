# Here I compare the backgrounds from NIFTy and GSAS-II on the same measured patterns.
# I keep this analysis seperate from my NIFTy-only figures.
import numpy as np
import paths
from data_io import load_case_data, unzipp_synchrotron
from main import load_inference, synchrotron_cases, synchrotron_data_folder
from plots import make_gsas_comparison_plot, make_background_comparison_figure, show_analysis_outputs
from NIFTy_GSASII_analysis import read_gsas_background_file, analyze_background_case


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
        two_theta = 2 * np.degrees(np.arcsin(data["q"] * NEUTRON_WAVELENGTH / (4 * np.pi)))
        datasets.append({**data, "label": label, "kind": "neutron", "peaks_to_show": peaks, "two_theta": two_theta})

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
        table, _peak_figure = analyze_background_case(case, folder)

        # I dont save a peak validation figure in this comparaison script.
        # The peak fitting results is still used for my area tables.
        show_analysis_outputs(table, full_figure, peak_figure=None)

        results[case["label"]] = {
            "table": table,
            "full_figure": full_figure,
            "fits": table.attrs["fit_results"],
        }

    background_figure = make_background_comparison_figure(
        datasets,
        paths.figures / "gsas_neutron_synchrotron",
    )
    return results, background_figure


if __name__ == "__main__":
    results, background_comparison_fig = main()
