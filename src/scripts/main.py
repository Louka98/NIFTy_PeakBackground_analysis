
import numpy as np
import paths
from data_io import load_case_data, load_npz_case, unzipp_synchrotron
from peak_analysis import analyze_signal, save_latex_table
from plots import make_plot, show_analysis_outputs


NPZ_CONTAINS_TOTAL = False


####-------##### DATA paths etc ####------##### 

data_folder = paths.data

synchrotron_data_folder = "synchrotron_results"

synchrotron_output_folder = paths.figures / "synchrotron"

neutron_output_folder = paths.figures / "neutron"

genData_output_folder = paths.figures / "genData"

unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)


def load_inference(npz_name, measured_name, wavelength, delimiter=None, skiprows=0): #read inferred background nd peaks
    settings = {"npz_file": data_folder / npz_name, "measured_file": data_folder / measured_name, "wavelength": wavelength, "delimiter": delimiter, "skiprows": skiprows}
    data = load_npz_case(settings)
    with np.load(settings["npz_file"]) as saved:
        if "peak_mean_rate" in saved and "peak_std_rate" in saved:
            data["denoised"] = np.asarray(saved["peak_mean_rate"], dtype=float)
            data["fitted_uncertainty"] = np.asarray(saved["peak_std_rate"], dtype=float)
            data["total_uncertainty"] = np.asarray(saved["total_std_rate"], dtype=float) if "total_std_rate" in saved else None
        elif NPZ_CONTAINS_TOTAL:
            data["total_uncertainty"] = data["fitted_uncertainty"]
            data["denoised"] = data["denoised"] - data["background"]
            data["fitted_uncertainty"] = None
        else:
            data["total_uncertainty"] = None
    return data


def run_case(case, kind, output_folder):
    folder = synchrotron_data_folder if kind == "synchrotron" else None
    data = load_case_data(case, folder, kind) if kind == "synchrotron" else case
    full_figure = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=output_folder, background_uncertainty=data.get("background_uncertainty"), total_uncertainty=data.get("total_uncertainty"))
    table, peak_figure = analyze_signal(case=case, data_folder_name=folder, data_kind=kind, peaks_to_show=case["peaks_to_show"], diffraction_type=kind)
    peak_figure.savefig(output_folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)
    save_latex_table(table, output_folder / f"{case['label']}_peak_areas.tex")
    show_analysis_outputs(table, full_figure, peak_figure)
    return table, full_figure, peak_figure

synchrotron_cases = [{'label': '1090', 'q_file': 'q1090.dat', 'measured_file': '10S1+90Background.integrated.subtracted_bkg.corr.2th.xye', 'denoised_file': 'Denoised_data_10salts_90background.dat', 'background_file': 'background_mean1090.dat', 'fitted_uncertainty_file': 'I_U1090.dat', 'peaks_to_show': [1, 6]}, {'label': '2080', 'q_file': 'q2080.dat', 'measured_file': '20S1+80Background.integrated.subtracted_bkg.corr.2th.xye', 'denoised_file': 'Denoised_data_20salts_80background.dat', 'background_file': 'background_mean2080.dat', 'fitted_uncertainty_file': 'I_U2080.dat', 'peaks_to_show': [3, 5]}, {'label': '5050', 'q_file': 'q5050.dat', 'measured_file': '50S1+50Background.integrated.subtracted_bkg.corr.2th.xye', 'denoised_file': 'Denoised_data_50salts_50background.dat', 'background_file': 'background_mean5050.dat', 'fitted_uncertainty_file': 'I_U5050.dat', 'peaks_to_show': [2, 8]}, {'label': '8020', 'q_file': 'q8020.dat', 'measured_file': '80S1+20Background.integrated.subtracted_bkg.corr.2th.xye', 'denoised_file': 'Denoised_data_80salts_20background.dat', 'background_file': 'background_mean8020.dat', 'fitted_uncertainty_file': 'I_U8020.dat', 'peaks_to_show': [3, 13]}]

synchrotron_figures = []
synchrotron_analysis = {}
for case in synchrotron_cases:
    table, full_figure, peak_figure = run_case(case, "synchrotron", synchrotron_output_folder)
    synchrotron_figures.append(full_figure)
    synchrotron_analysis[case["label"]] = {"table": table, "figure": peak_figure}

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



# data_folder = paths.data

# # Synchrotron data
# synchrotron_zip = data_folder / "synchrotron_results.zip"
# synchrotron_data_folder = "synchrotron_results"
# synchrotron_output_folder = paths.figures / "synchrotron"

# # Neutron data
# neutron_files = {
#     "s": data_folder / "augmented_silicon.npz",
#     "sa": data_folder / "Silicon_Anatoliy.npz",
#     "mcstas": data_folder / "Avg_silicon_McStas.npz",
# }
# neutron_output_folder = paths.figures / "neutron"

# # FullProf reference peak areas
# fullprof_areas_file = data_folder / "Fullprof_RA_Si.dat"

# # Generated Gaussian peaks
# genData_file = data_folder / "fake_diff_posterior.npz"
# genData_output_folder = paths.figures / "genData"

# # Create output folders
# synchrotron_output_folder.mkdir(parents=True, exist_ok=True)
# neutron_output_folder.mkdir(parents=True, exist_ok=True)
# genData_output_folder.mkdir(parents=True, exist_ok=True)

# # Only the synchrotron archive needs extraction
# unzipp_synchrotron(synchrotron_zip, data_folder)




# synchrotron_cases = [
#     {
#         "label": "1090",
#         "q_file": "q1090.dat",
#         "measured_file":
#             "10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
#         "denoised_file": "Denoised_data_10salts_90background.dat",
#         "background_file": "background_mean1090.dat",
#         "fitted_uncertainty_file": "I_U1090.dat",
#         "peaks_to_show": [1, 6],
#     },
#     {
#         "label": "2080",
#         "q_file": "q2080.dat",
#         "measured_file":
#             "20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
#         "denoised_file": "Denoised_data_20salts_80background.dat",
#         "background_file": "background_mean2080.dat",
#         "fitted_uncertainty_file": "I_U2080.dat",
#         "peaks_to_show": [3, 5],
#     },
#     {
#         "label": "5050",
#         "q_file": "q5050.dat",
#         "measured_file":
#             "50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
#         "denoised_file": "Denoised_data_50salts_50background.dat",
#         "background_file": "background_mean5050.dat",
#         "fitted_uncertainty_file": "I_U5050.dat",
#         "peaks_to_show": [2, 8],
#     },
#     {
#         "label": "8020",
#         "q_file": "q8020.dat",
#         "measured_file":
#             "80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
#         "denoised_file": "Denoised_data_80salts_20background.dat",
#         "background_file": "background_mean8020.dat",
#         "fitted_uncertainty_file": "I_U8020.dat",
#         "peaks_to_show": [3, 13],
#     },
# ]



# #results storing: 

# synchrotron_figures = []
# synchrotron_analysis = {}

# #Synchrotron analysis starts..
# for case in synchrotron_cases:
#     data = load_case_data(case=case, data_folder_name=synchrotron_data_folder, data_kind="synchrotron") #extracts data from each case
#     #plot measured, posterior mean and uncertainty + background mean.
#     fig = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=synchrotron_output_folder)
    
#     synchrotron_figures.append(fig) 

#     df_pub, peak_fig = analyze_signal( #peak area calculation for synchrotron data
#         case=case, data_folder_name=synchrotron_data_folder, data_kind="synchrotron", peaks_to_show=case["peaks_to_show"],diffraction_type="synchrotron")
    
#     peak_fig.savefig( #save subplots of the chosen peaks in the synchrotron output folder 
#     synchrotron_output_folder / f"{case['label']}_peak_validation.pdf",
#     bbox_inches="tight",
#     dpi=600  
#       )
    
#     df_pub.to_latex(synchrotron_output_folder / f"{case['label']}_peak_areas.tex", index=False) #save the numerical results of the peak analysis in a csv file
#     if os.environ.get("SHOW_ANALYSIS_PLOTS") == "1":
#         show_analysis_outputs(df_pub)
#     else:
# #        plt.close(fig)
#         plt.close(peak_fig)
#     synchrotron_analysis[case["label"]] = { #saves in a dict the dataframe with numerical results and figure with subplots for each case/diffraction pattern
#         "table": df_pub,
#         "figure": peak_fig
#     }
    
# #Neutron analysis ends.. 


# #extract info from a y2o3 neutron diffraction pattern file:
# #y2o3_meas = np.loadtxt(Path(neutron_data_folder) / "y2o3_measured.txt", comments="#")
# #y2o3_infer = np.load(Path(neutron_data_folder) / "y2o3_inference.npz")


# # neutron_cases = [

# #     {
# #         "label": "sa",
# #         "q_file": "qsa.dat",
# #         "measured_file": "i_sa.dat",
# #         "measured_uncertainty_file": "silicon_uncer.dat",
# #         "denoised_file": "p_sa.dat",
# #         "fitted_uncertainty_file": "pu_sa.dat",
# #         "background_file": "b_sa.dat",
# #         "peaks_to_show": [1, 11],
# #     },
# #     {
# #         "label": "s",
# #         "q_file": "qs.dat",
# #         "measured_file": "i_s.dat",
# #         "measured_uncertainty_file": "silicon_uncer.dat",
# #         "denoised_file": "p_s.dat",
# #         "fitted_uncertainty_file": "pu_s.dat",
# #         "background_file": "b_s.dat",
# #         "peaks_to_show": [2, 5],
# #     },
# # ]

# data_sa = load_npz_case({
#     "npz_file": data_folder / "Silicon_Anatoliy.npz",
#     "measured_file": data_folder / "SiliconStandard.dat",
#     "wavelength": 1.5485,
# })

# data_s = load_npz_case({
#     "npz_file": data_folder / "augmented_silicon.npz",
#     "measured_file": data_folder / "augmented_silicon.dat",
#     "wavelength": 1.5485,
# })

# data_mcstas = load_npz_case({
#     "npz_file": data_folder / "Avg_silicon_McStas.npz",
#     "measured_file": data_folder / "Avg_Silicon_McStas.dat",
#     "wavelength": 1.5485,
# })

# data_gen = load_npz_case({"npz_file": genData_file, "measured_file": data_folder / "generated_diffraction_pattern.csv", "wavelength": 3.0, "delimiter": ",", "skiprows": 1})

# # for data in [data_sa, data_s, data_mcstas, data_gen]:  #removes inferred background from inferrend full diff patterns
# #     data["denoised"] = data["denoised"] - data["background"]
    
    
# fullprof_relative = 100 * np.loadtxt(fullprof_areas_file, comments="#", ndmin=1)
# neutron_cases = [
#     {
#         "label": "sa",
#         "q": data_sa["q"],
#         "measured": data_sa["measured"],
#         "measured_uncertainty": data_sa["measured_uncertainty"],
#         "denoised": data_sa["denoised"],
#         "fitted_uncertainty": data_sa["fitted_uncertainty"],
#         "background": data_sa["background"],
#         "background_uncertainty": data_sa["background_uncertainty"],
#         "peaks_to_show": [1, 11],
#         "fullprof_relative": fullprof_relative
#     },
#     {
#         "label": "s",
#         "q": data_s["q"],
#         "measured": data_s["measured"],
#         "measured_uncertainty": data_s["measured_uncertainty"],
#         "denoised": data_s["denoised"],
#         "fitted_uncertainty": data_s["fitted_uncertainty"],
#         "background": data_s["background"],
#         "background_uncertainty": data_s["background_uncertainty"],
#         "peaks_to_show": [2, 5],
#     },
#     {
#         "label": "mcstas",
#         "q": data_mcstas["q"],
#         "measured": data_mcstas["measured"],
#         "measured_uncertainty": data_mcstas["measured_uncertainty"],
#         "denoised": data_mcstas["denoised"],
#         "fitted_uncertainty": data_mcstas["fitted_uncertainty"],
#         "background": data_mcstas["background"],
#         "background_uncertainty": data_mcstas["background_uncertainty"],
#         "peaks_to_show": [3, 7],  
# },
# ]

# neutron_figures = {}
# neutron_tables = {}
# neutron_peak_figures = {}

# for case in neutron_cases:
#     data = case

#     full_figure = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=neutron_output_folder)

#     area_table, peak_figure = analyze_signal(case=case, data_folder_name=None, data_kind="neutron", peaks_to_show=case["peaks_to_show"], diffraction_type="neutron")

#     peak_figure.savefig(neutron_output_folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)

#     area_table.to_latex(neutron_output_folder / f"{case['label']}_peak_areas.tex", index=False)

#     neutron_figures[case["label"]] = full_figure
#     neutron_tables[case["label"]] = area_table
#     neutron_peak_figures[case["label"]] = peak_figure

#     if os.environ.get("SHOW_ANALYSIS_PLOTS") == "1":
#         show_analysis_outputs(area_table)
#     else:
#         #plt.close(full_figure)
#         plt.close(peak_figure)
    
    
    

# generated_gaussian_peaks = [
#     {
#         "label": "genData",
#         "q": data_gen["q"],
#         "measured": data_gen["measured"],
#         "measured_uncertainty": data_gen["measured_uncertainty"],
#         "denoised": data_gen["denoised"],
#         "fitted_uncertainty": data_gen["fitted_uncertainty"],
#         "background": data_gen["background"],
#         "background_uncertainty": data_gen["background_uncertainty"],
#         "peaks_to_show": [3, 4],
#     },
# ]

# genData_figures = {}
# genData_tables = {}
# genData_peak_figures = {}

# for case in generated_gaussian_peaks:
#     data = case

#     full_figure = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=genData_output_folder)

#     area_table, peak_figure = analyze_signal(case=case, data_folder_name=None, data_kind="generated", peaks_to_show=case["peaks_to_show"], diffraction_type="generated")

#     peak_figure.savefig(genData_output_folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)

#     area_table.to_latex(genData_output_folder / f"{case['label']}_peak_areas.tex", index=False)

#     genData_figures[case["label"]] = full_figure
#     genData_tables[case["label"]] = area_table
#     genData_peak_figures[case["label"]] = peak_figure

#     if os.environ.get("SHOW_ANALYSIS_PLOTS") == "1":
#         show_analysis_outputs(area_table)
#     else:
#      #   plt.close(full_figure)
#         plt.close(peak_figure)