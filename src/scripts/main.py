
import paths
from data_io import *
from plots import *
from peak_analysis import *
from pathlib import Path
####-------##### DATA paths etc ####------#####

data_folder = paths.data

synchrotron_zip = paths.data / "synchrotron_results.zip"   #data path to Zenodo
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron" #folder to save output figures

neutron_zip = paths.data / "neutron_results.zip"
neutron_data_folder = "neutron_results"
neutron_output_folder = paths.figures / "neutron" #folder to save output figures

synchrotron_output_folder.mkdir(parents=True, exist_ok=True) 
neutron_output_folder.mkdir(parents=True, exist_ok=True)


unzipp_synchrotron(synchrotron_zip, data_folder)  #these are functions from data_io script to unzipp the zip folders
unzipp_neutron(neutron_zip, data_folder)


synchrotron_cases = [
    {
        "label": "1090",
        "q_file": "q1090.dat",
        "measured_file":
            "10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_10salts_90background.dat",
        "background_file": "background_mean1090.dat",
        "fitted_uncertainty_file": "I_U1090.dat",
        "peaks_to_show": [1, 6],
    },
    {
        "label": "2080",
        "q_file": "q2080.dat",
        "measured_file":
            "20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_20salts_80background.dat",
        "background_file": "background_mean2080.dat",
        "fitted_uncertainty_file": "I_U2080.dat",
        "peaks_to_show": [3, 5],
    },
    {
        "label": "5050",
        "q_file": "q5050.dat",
        "measured_file":
            "50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_50salts_50background.dat",
        "background_file": "background_mean5050.dat",
        "fitted_uncertainty_file": "I_U5050.dat",
        "peaks_to_show": [2, 8],
    },
    {
        "label": "8020",
        "q_file": "q8020.dat",
        "measured_file":
            "80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_80salts_20background.dat",
        "background_file": "background_mean8020.dat",
        "fitted_uncertainty_file": "I_U8020.dat",
        "peaks_to_show": [3, 13],
    },
]


neutron_cases = [
    {
        "label": "ms",
        "q_file": "qms.dat",
        "measured_file": "i_ms.dat",
        "measured_uncertainty_file": "silicon_mcstas_uncer.dat",
        "denoised_file": "p_ms.dat",
        "fitted_uncertainty_file": "pu_ms.dat",
        "background_file": "b_ms.dat",
        "peaks_to_show": [3, 4],
    },
    {
        "label": "sa",
        "q_file": "qsa.dat",
        "measured_file": "i_sa.dat",
        "measured_uncertainty_file": "silicon_uncer.dat",
        "denoised_file": "p_sa.dat",
        "fitted_uncertainty_file": "pu_sa.dat",
        "background_file": "b_sa.dat",
        "peaks_to_show": [1, 11],
    },
    {
        "label": "s",
        "q_file": "qs.dat",
        "measured_file": "i_s.dat",
        "measured_uncertainty_file": "silicon_uncer.dat",
        "denoised_file": "p_s.dat",
        "fitted_uncertainty_file": "pu_s.dat",
        "background_file": "b_s.dat",
        "peaks_to_show": [2, 5],
    },
]


#results storing: 

synchrotron_figures = []
synchrotron_analysis = {}

#Synchrotron analysis starts..
for case in synchrotron_cases:
    data = load_case_data(case=case, data_folder_name=synchrotron_data_folder, data_kind="synchrotron") #extracts data from each case
    #plot measured, posterior mean and uncertainty + background mean.
    fig = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"], background=data["background"], output_folder=synchrotron_output_folder)
    
    synchrotron_figures.append(fig) 

    df_pub, peak_fig = analyze_signal( #peak area calculation for synchrotron data
        case=case, data_folder_name=synchrotron_data_folder, data_kind="synchrotron", peaks_to_show=case["peaks_to_show"], synchrotron=True)
    
    peak_fig.savefig( #save subplots of the chosen peaks in the synchrotron output folder 
    synchrotron_output_folder / f"{case['label']}_peak_validation.pdf",
    bbox_inches="tight",
    dpi=600  
      )
    
    df_pub.to_latex(synchrotron_output_folder / f"{case['label']}_peak_areas.tex", index=False) #save the numerical results of the peak analysis in a csv file
    plt.close(peak_fig)
    synchrotron_analysis[case["label"]] = { #saves in a dict the dataframe with numerical results and figure with subplots for each case/diffraction pattern
        "table": df_pub,
        "figure": peak_fig
    }
    
#Neutron analysis ends.. 


#extract info from a y2o3 neutron diffraction pattern file:
#y2o3_meas = np.loadtxt(Path(neutron_data_folder) / "y2o3_measured.txt", comments="#")
#y2o3_infer = np.load(Path(neutron_data_folder) / "y2o3_inference.npz")


# neutron_cases = [
#     {
#         "label": "y2o3",
#         "q_file": y2o3_infer["data_x"] ,
#         "measured_file": y2o3_infer["data_y"],
#         "measured_uncertainty_file": y2o3_meas[:,2],
#         "denoised_file": y2o3_infer["posterior_mean_rate"],
#         "fitted_uncertainty_file": y2o3_infer["posterior_std_rate"],
#         "background_file": y2o3_infer["bkg_mean"],
#         "peaks_to_show": [3, 4],
#     },
#     {
#         "label": "sa",
#         "q_file": "qsa.dat",
#         "measured_file": "i_sa.dat",
#         "measured_uncertainty_file": "silicon_uncer.dat",
#         "denoised_file": "p_sa.dat",
#         "fitted_uncertainty_file": "pu_sa.dat",
#         "background_file": "b_sa.dat",
#         "peaks_to_show": [1, 11],
#     },
#     {
#         "label": "s",
#         "q_file": "qs.dat",
#         "measured_file": "i_s.dat",
#         "measured_uncertainty_file": "silicon_uncer.dat",
#         "denoised_file": "p_s.dat",
#         "fitted_uncertainty_file": "pu_s.dat",
#         "background_file": "b_s.dat",
#         "peaks_to_show": [2, 5],
#     },
# ]



neutron_figures = {}
neutron_tables = {}
neutron_peak_figures = {}

for case in neutron_cases:

    data = load_case_data(case=case, data_folder_name=neutron_data_folder, data_kind="neutron")

    full_figure = make_plot(label=case["label"], q=data["q"], measured=data["measured"], denoised=data["denoised"], uncertainty=data["fitted_uncertainty"],
        background=data["background"],
        output_folder=neutron_output_folder)

    area_table, peak_figure = analyze_signal(
        case=case,
        data_folder_name=neutron_data_folder,
        data_kind="neutron",
        peaks_to_show=case["peaks_to_show"],
        synchrotron=False)

    peak_figure.savefig(neutron_output_folder / f"{case['label']}_peak_validation.pdf", bbox_inches="tight", dpi=600)

    area_table.to_latex(neutron_output_folder / f"{case['label']}_peak_areas.tex", index=False)

    neutron_figures[case["label"]] = full_figure
    neutron_tables[case["label"]] = area_table
    neutron_peak_figures[case["label"]] = peak_figure

    plt.close(peak_figure)