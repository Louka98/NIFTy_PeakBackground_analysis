import zipfile
import matplotlib
matplotlib.use("Agg")
from data_io import *
from plots import *
from helper_functions import *
import paths
from NIFTy_GSASII_analysis import *


####-------##### DATA paths etc ####------#####

data_folder = paths.data

synchrotron_zip = paths.data / "synchrotron_results.zip"
synchrotron_data_folder = "synchrotron_results"
synchrotron_output_folder = paths.figures / "synchrotron_NIFTy_GSASII"

neutron_zip = paths.data / "neutron_results.zip"
neutron_data_folder = "neutron_results"
neutron_output_folder = paths.figures / "neutron_NIFTy_GSASII"


gsas_zip = paths.data / "gsas_neutron_synchrotron.zip"
gsas_folder = "gsas_neutron_synchrotron"
gsas_output_folder = paths.figures / "gsas_neutron_synchrotron"


synchrotron_output_folder.mkdir(parents=True, exist_ok=True)
neutron_output_folder.mkdir(parents=True, exist_ok=True)
gsas_output_folder.mkdir(parents=True, exist_ok=True)


#extract the downloaded data from Zenodo:

with zipfile.ZipFile(synchrotron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(neutron_zip, "r") as zf:
    zf.extractall(data_folder)

with zipfile.ZipFile(gsas_zip, "r") as zf:
    zf.extractall(data_folder / gsas_folder)
    
    
####---- Read GSAS-II backgrounds ----####

d1090 = read_gsas_background("bckg1090.txt", data_folder, gsas_folder)  #synchrotron 10% salts 90% SiO2
d2080 = read_gsas_background("bckg2080.txt", data_folder, gsas_folder)  #synchrotron 20% salts 80% SiO2
d5050 = read_gsas_background("bckg5050.txt", data_folder, gsas_folder)  #synchrotron 50% salts 50% SiO2
d8020 = read_gsas_background("bckg8020.txt", data_folder, gsas_folder)   #synchrotron 80% salts 20% SiO2

ds = read_gsas_background("silicon.txt", data_folder, gsas_folder) #neutron experimental peaks with simulated background 
dsa = read_gsas_background("silicon_anatoliy.txt", data_folder, gsas_folder) #gsas background for silicon experimental 
#dms = read_gsas_background("silicon_mcstas.txt", data_folder, gsas_folder) #tb replaced
dy2o3 = read_gsas_background("y2o3_gsas.txt", data_folder, gsas_folder) #gsas background for neutron y2o3 experimental 



synchrotron_cases = [
    dict(
        label="1090",
        x_file="q1090.dat",
        measured_file="10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean1090.dat",
        nifty_uncertainty_file="I_U1090.dat",
        gsas_background=d1090,
        peaks_to_show=[1, 6],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_10salts_90background.dat"
        
    ),
    dict(
        label="2080",
        x_file="q2080.dat",
        measured_file="20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean2080.dat",
        nifty_uncertainty_file="I_U2080.dat",
        gsas_background=d2080,
        peaks_to_show=[3, 5],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_20salts_80background.dat"
    ),
    dict(
        label="5050",
        x_file="q5050.dat",
        measured_file="50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean5050.dat",
        nifty_uncertainty_file="I_U5050.dat",
        gsas_background=d5050,
        peaks_to_show=[2, 8],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_50salts_50background.dat"
    ),
    dict(
        label="8020",
        x_file="q8020.dat",
        measured_file="80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        nifty_background_file="background_mean8020.dat",
        nifty_uncertainty_file="I_U8020.dat",
        gsas_background=d8020,
        peaks_to_show=[3, 13],
        kind="synchrotron",
        nifty_peak_file="Denoised_data_80salts_20background.dat"
    ),
]


neutron_cases = [
    dict(
        label="s",
        x_file="qs.dat",
        measured_file="i_s.dat",
        nifty_background_file="b_s.dat",
        nifty_uncertainty_file="pu_s.dat",
        gsas_background=ds,
        peaks_to_show=[2, 5],
        kind="neutron",
        nifty_peak_file="p_s.dat"
        
    ),
    dict(
        label="sa",
        x_file="qsa.dat",
        measured_file="i_sa.dat",
        nifty_background_file="b_sa.dat",
        nifty_uncertainty_file="pu_sa.dat",
        gsas_background=dsa,
        peaks_to_show=[1, 11],
        kind="neutron",
        nifty_peak_file="p_sa.dat"
    ),
    dict(
        label="y2o3",
        x_file="qy2o3.dat",
        measured_file="i_y2o3.dat",
        nifty_background_file="b_y2o3.dat",
        nifty_uncertainty_file="pu_y2o3.dat",
        gsas_background=dy2o3,
        peaks_to_show=[3, 4],
        kind="neutron",
        nifty_peak_file="p_y2o3.dat"
    ),
]


####---- Load datasets ----####


datasets = []

for case in synchrotron_cases:
    datasets.append(load_comparison_case(case, synchrotron_data_folder))

for case in neutron_cases:
    datasets.append(load_comparison_case(case, neutron_data_folder))


####---- Plot seven-panel background comparisons between GSAS and nIFTy ----####


background_comparison_fig = make_background_comparison_figure(
    datasets=datasets,
    output_folder=gsas_output_folder,
)

#calculate and return peak area saved in a latex file

peak_area_comparison, peak_fit_results = compare_peak_areas_after_background_subtraction(datasets)
peak_area_pub_table = make_peak_area_latex_table(df=peak_area_comparison, output_folder=gsas_output_folder)