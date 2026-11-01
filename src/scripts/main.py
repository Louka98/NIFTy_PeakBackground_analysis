import numpy as np
import paths
from data_io import load_case_data, load_npz_case, unzipp_synchrotron
from peak_analysis import analyze_signal, save_latex_table
from plots import make_plot, show_analysis_outputs


# False because these corrected files contains peaks only.
NPZ_CONTAINS_TOTAL = False


# Data folders and output folders

data_folder = paths.data

synchrotron_data_folder = "synchrotron_results"

synchrotron_output_folder = paths.figures / "synchrotron"

neutron_output_folder = paths.figures / "neutron"

genData_output_folder = paths.figures / "genData"



def load_inference(npz_name, measured_name, wavelength, delimiter=None, skiprows=0): # here I read the inferred peaks and background
    # Same input files as before, x is converted to Q in load_npz_case.
    settings = {"npz_file": data_folder / npz_name, "measured_file": data_folder / measured_name, "wavelength": wavelength, "delimiter": delimiter, "skiprows": skiprows}
    data = load_npz_case(settings)
    # I keep the angles too, so I can check the GSAS grid later.
    with np.load(settings["npz_file"]) as saved:
        saved_two_theta = saved["data_x"].copy()
        if "peak_mean_rate" in saved and "peak_std_rate" in saved:
            data["denoised"] = np.asarray(saved["peak_mean_rate"], dtype=float)
            data["fitted_uncertainty"] = np.asarray(saved["peak_std_rate"], dtype=float)
            data["total_uncertainty"] = np.asarray(saved["total_std_rate"], dtype=float) if "total_std_rate" in saved else None
        elif NPZ_CONTAINS_TOTAL:
            data["total_uncertainty"] = data["fitted_uncertainty"]
            data["denoised"] = data["denoised"] - data["background"]
            data["fitted_uncertainty"] = None
        else:
            data["total_uncertainty"] = np.asarray(saved["total_std_rate"], dtype=float) if "total_std_rate" in saved else None
    data["two_theta"] = np.asarray(saved_two_theta, dtype=float)
    return data


def run_case(case, kind, output_folder):
    # First the full pattern, then the peak areas and the chosen peaks.
    folder = synchrotron_data_folder if kind == "synchrotron" else None
    data = load_case_data(case, folder, kind) if kind == "synchrotron" else case
    full_figure = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=output_folder, background_uncertainty=data.get("background_uncertainty"), total_uncertainty=data.get("total_uncertainty"))
    table, peak_figure = analyze_signal(case={**data, **case}, data_folder_name=folder, data_kind=kind, peaks_to_show=case["peaks_to_show"], diffraction_type=kind)
    peak_figure.savefig(output_folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)
    save_latex_table(table, output_folder / f"{case['label']}_peak_areas.tex")
    # I check the plots and table before going to the next pattern.
    show_analysis_outputs(table, full_figure, peak_figure)
    return table, full_figure, peak_figure

synchrotron_cases = [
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
        'peaks_to_show': [1, 13],
    },
]


def main():
    unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)
    synchrotron_figures = []
    synchrotron_analysis = {}
    for case in synchrotron_cases:
        table, full_figure, peak_figure = run_case(case, "synchrotron", synchrotron_output_folder)
        synchrotron_figures.append(full_figure)
        synchrotron_analysis[case["label"]] = {"table": table, "figure": peak_figure, "full_figure": full_figure, "peak_figure": peak_figure}
    
    data_sa = load_inference("Silicon_Anatoliy.npz", "SiliconStandard.dat", 1.5485)
    data_s = load_inference("augmented_silicon.npz", "augmented_silicon.dat", 1.5485)
    data_mcstas = load_inference("Avg_silicon_McStas.npz", "Avg_Silicon_McStas.dat", 1.5485)
    data_gen = load_inference("generated_fake_diff.npz", "generated_diffraction_pattern.csv", 3.0, delimiter=",", skiprows=1)
    fullprof_relative = 100 * np.loadtxt(data_folder / "Fullprof_RA_Si.dat", comments="#", ndmin=1)
    neutron_cases = [
        {**data_sa, "label": "sa", "peaks_to_show": [1, 11], "fullprof_relative": fullprof_relative},
        {**data_s, "label": "s", "peaks_to_show": [2, 5]},
        {**data_mcstas, "label": "mcstas", "peaks_to_show": [3, 7]},
    ]
    neutron_figures, neutron_tables, neutron_peak_figures = {}, {}, {}
    for case in neutron_cases:
        table, full_figure, peak_figure = run_case(case, "neutron", neutron_output_folder)
        neutron_figures[case["label"]] = full_figure
        neutron_tables[case["label"]] = table
        neutron_peak_figures[case["label"]] = peak_figure
    
    generated_gaussian_peaks = [{**data_gen, "label": "genData", "wavelength": 3.0, "peaks_to_show": [3, 4]}]
    genData_figures, genData_tables, genData_peak_figures = {}, {}, {}
    for case in generated_gaussian_peaks:
        table, full_figure, peak_figure = run_case(case, "generated", genData_output_folder)
        genData_figures[case["label"]] = full_figure
        genData_tables[case["label"]] = table
        genData_peak_figures[case["label"]] = peak_figure
    return {"synchrotron": synchrotron_analysis, "neutron_tables": neutron_tables, "neutron_figures": neutron_figures, "neutron_peak_figures": neutron_peak_figures, "generated_tables": genData_tables, "generated_figures": genData_figures, "generated_peak_figures": genData_peak_figures}


if __name__ == "__main__":
    results = main()
