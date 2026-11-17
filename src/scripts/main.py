import argparse
import os
import numpy as np
from matplotlib import pyplot as plt
import paths
from data_io import load_case_data, load_npz_case, unzipp_synchrotron
from peak_analysis import analyze_signal, save_latex_table, save_table_image
from plots import make_plot, show_analysis_outputs

data_folder = paths.data
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron"
neutron_output_folder = paths.figures / "neutron"
genData_output_folder = paths.figures / "genData"


def load_inference(npz_name, measured_name, wavelength, delimiter=None, skiprows=0):
    # The saved npz contains the inferred peaks and background.
    settings = {
        "npz_file": data_folder / npz_name,
        "measured_file": data_folder / measured_name,
        "wavelength": wavelength,
        "delimiter": delimiter,
        "skiprows": skiprows,
    }
    data = load_npz_case(settings)

    with np.load(settings["npz_file"]) as saved:
        data["two_theta"] = saved["data_x"].copy()
        if "peak_mean_rate" in saved and "peak_std_rate" in saved:
            data["denoised"] = saved["peak_mean_rate"].copy()
            data["fitted_uncertainty"] = saved["peak_std_rate"].copy()
        data["total_uncertainty"] = saved["total_std_rate"].copy() if "total_std_rate" in saved else None
    return data


def run_case(case, kind, output_folder):
    # Figures and tables are made from the same loaded data.
    folder = synchrotron_data_folder if kind == "synchrotron" else None
    data = load_case_data(case, folder, kind) if kind == "synchrotron" else case
    output_folder.mkdir(parents=True, exist_ok=True)

    full_figure = make_plot(
        case["label"], data["q"], data["measured"], data["denoised"],
        data["fitted_uncertainty"], data["background"], output_folder,
        background_uncertainty=data.get("background_uncertainty"),
        total_uncertainty=data.get("total_uncertainty"),
    )
    table, peak_figure = analyze_signal({**data, **case}, folder, kind, case["peaks_to_show"], kind)
    label = case["label"]
    peak_figure.savefig(output_folder / f"{label}_peak_validation.pdf", bbox_inches="tight")
    save_latex_table(table, output_folder / f"{label}_peak_areas.tex")

    # I also save a PNG so I can see the table easily.
    table_file = output_folder / f"{label}_peak_areas.png"
    save_table_image(table, table_file)
    table.attrs["table_image"] = str(table_file)
    show_analysis_outputs(table, full_figure, peak_figure)
    return table, full_figure, peak_figure


synchrotron_cases = [ #prepapres for data file names before downloading them from zenodo
    {
        'label': '1090',
        'q_file': 'q1090.dat',
        'measured_file': '10S1+90Background.integrated.subtracted_bkg.corr.2th.xye',
        'denoised_file': 'Denoised_data_10salts_90background.dat',
        'background_file': 'background_mean1090.dat',
        'fitted_uncertainty_file': 'I_U1090.dat',
        'peaks_to_show': [1, 6],
    },
    {
        'label': '2080',
        'q_file': 'q2080.dat',
        'measured_file': '20S1+80Background.integrated.subtracted_bkg.corr.2th.xye',
        'denoised_file': 'Denoised_data_20salts_80background.dat',
        'background_file': 'background_mean2080.dat',
        'fitted_uncertainty_file': 'I_U2080.dat',
        'peaks_to_show': [3, 5],
    },
    {
        'label': '5050',
        'q_file': 'q5050.dat',
        'measured_file': '50S1+50Background.integrated.subtracted_bkg.corr.2th.xye',
        'denoised_file': 'Denoised_data_50salts_50background.dat',
        'background_file': 'background_mean5050.dat',
        'fitted_uncertainty_file': 'I_U5050.dat',
        'peaks_to_show': [2, 8],
    },
    {
        'label': '8020',
        'q_file': 'q8020.dat',
        'measured_file': '80S1+20Background.integrated.subtracted_bkg.corr.2th.xye',
        'denoised_file': 'Denoised_data_80salts_20background.dat',
        'background_file': 'background_mean8020.dat',
        'fitted_uncertainty_file': 'I_U8020.dat',
        'peaks_to_show': [2, 13],
    },
]


def main():
    unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)
    synchrotron_analysis = {}
    for case in synchrotron_cases:
        table, full_fig, peak_fig = run_case(case, "synchrotron", synchrotron_output_folder)
        synchrotron_analysis[case["label"]] = {"table": table, "figure": peak_fig,
                                              "full_figure": full_fig, "peak_figure": peak_fig}

    # Silicon data from the saved NIFTy files.
    sa = load_inference("Silicon_anatoliy.npz", "SiliconStandard.dat", 1.5485)
    s = load_inference("Silicon_augmented.npz", "augmented_silicon.dat", 1.5485)
    mcstas = load_inference("Avg_silicon_McStas.npz", "Avg_Silicon_McStas.dat", 1.5485)
    fullprof = 100 * np.loadtxt(data_folder / "Fullprof_RA_Si.dat", comments="#", ndmin=1)
    neutron_cases = [
        {**sa, "label": "sa", "peaks_to_show": [1, 11], "fullprof_relative": fullprof},
        {**s, "label": "s", "peaks_to_show": [2, 5]},
        {**mcstas, "label": "mcstas", "peaks_to_show": [3, 7]},
    ]

    neutron_tables, neutron_figures, neutron_peak_figures = {}, {}, {}
    for case in neutron_cases:
        table, full_fig, peak_fig = run_case(case, "neutron", neutron_output_folder)
        neutron_tables[case["label"]] = table
        neutron_figures[case["label"]] = full_fig
        neutron_peak_figures[case["label"]] = peak_fig

    # The generated gaussian data uses its own wavelength.
    generated = load_inference("generated_fake_diff.npz", "generated_diffraction_pattern.csv", 3.0,
                               delimiter=",", skiprows=1)
    case = {**generated, "label": "genData", "wavelength": 3.0, "peaks_to_show": [3, 4]}
    gen_table, gen_fig, gen_peak_fig = run_case(case, "generated", genData_output_folder)

    return {
        "synchrotron": synchrotron_analysis,
        "neutron_tables": neutron_tables,
        "neutron_figures": neutron_figures,
        "neutron_peak_figures": neutron_peak_figures,
        "generated_tables": {"genData": gen_table},
        "generated_figures": {"genData": gen_fig},
        "generated_peak_figures": {"genData": gen_peak_fig},
    }


if __name__ == "__main__":

    results = main()
    plt.show()
