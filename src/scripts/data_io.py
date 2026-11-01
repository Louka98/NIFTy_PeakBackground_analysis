
import zipfile
import numpy as np
import paths
from pathlib import Path
####---- Reading data ----####

def unzipp_synchrotron(synchrotron_zip, data_folder):
    with zipfile.ZipFile(synchrotron_zip, "r") as zf:
         zf.extractall(data_folder)

def unzipp_neutron(neutron_zip, data_folder):
      with zipfile.ZipFile(neutron_zip, "r") as zf:
           zf.extractall(data_folder)

def unzipp_genData(genData_zip, data_folder):
      with zipfile.ZipFile(genData_zip, "r") as zf:
           zf.extractall(data_folder)
           
           
           
           
#extract .npz files content:

def load_npz_case(case):
    #original = np.loadtxt(case["measured_file"])
    original = np.loadtxt(case["measured_file"], delimiter=case.get("delimiter"), skiprows=case.get("skiprows", 0))
    measured_uncertainty = original[:, 2]
    
    with np.load(case["npz_file"]) as data:
        two_theta = data["data_x"]
        wavelength = case["wavelength"]

        if original.shape[0] != len(two_theta) or not np.allclose(original[:, 0], two_theta, rtol=0, atol=5.1e-4):
            raise ValueError("The original and .npz angular grids do not match.")

        q = 4 * np.pi * np.sin(np.radians(two_theta / 2)) / wavelength

        return {
            "q": q,
            "measured": data["data_y"],
            "measured_uncertainty": measured_uncertainty,
            "denoised": data["posterior_mean_rate"],
            "fitted_uncertainty": data["posterior_std_rate"],
            "background": data["background_mean_rate"],
            "background_uncertainty": data["background_std_rate"],
        }    
####---- get x axis, y axis, measured uncertainty/data point, and peak indices in a diffraction pattern:

def read_array(folder, filename):
      return np.loadtxt(paths.data / folder / filename)
    

def get_x(array):
    array = np.asarray(array)
    if array.ndim == 1:
        return array.astype(float)
    return array[:, 0].astype(float) #returns first column of every 3 columns-like diffraction pattern


def get_y(array):
    array = np.asarray(array)
    if array.ndim == 1:
        return array.astype(float)
    return array[:, 1].astype(float)   #considers the 2nd column as the intensities


def read_gsas_background(filename, data_folder, gsas_folder):
  
    #matches = list(data_folder.rglob("bckg1090.txt")) to look for any path

    return np.loadtxt(data_folder / gsas_folder / gsas_folder / filename, skiprows=1)[:, -1]

def get_synchrotron_measured_uncertainty(measured_array):

    measured_array = np.asarray(measured_array)

    if measured_array.ndim != 2 or measured_array.shape[1] < 3: #checks for file strcuture
        raise ValueError(
            "Synchrotron measured uncertainty expected in column 2 "
        )

    return measured_array[:, 2].astype(float)   #uncertainty is expected to be in the 2nd column (after 0 and 1 columns) 




def load_case_data(case, data_folder_name, data_kind):
    #read all files stored in Zenodo from the unzipped folder above
    q_array = read_array(data_folder_name, case["q_file"]) #scattering vector q
    measured_array = read_array(data_folder_name, case["measured_file"]) #2theta, intensity, uncertainty
    denoised_array = read_array(data_folder_name, case["denoised_file"]) #inference vectors (peak posterior mean, and uncertainty)
    background_array = read_array(data_folder_name, case["background_file"]) #Background posterior mean 
    fitted_uncertainty_array = read_array(data_folder_name, case["fitted_uncertainty_file"]) #posterior uncertainty 
   # measured_uncertainty_neutron = read_array(data_folder_name, case["measured_uncertainty_file"]) #uncertainty for neutron data
    q = get_x(q_array)
    measured = get_y(measured_array)
    denoised = get_y(denoised_array)
    background = get_y(background_array)
    fitted_uncertainty = get_y(fitted_uncertainty_array)


    if data_kind == "synchrotron":
        measured_uncertainty = get_synchrotron_measured_uncertainty(measured_array)
    elif data_kind == "neutron":
        measured_uncertainty = get_y(read_array(data_folder_name, case["measured_uncertainty_file"])) #uncertainty of neutron diffraction is stored in a different file
    else:
        if data_kind == "generated": 
            measured_uncertainty = 0

    #returns structured results for each case/ diffraction pattern
    return {
        "label": case["label"],
        "q": q,
        "measured": measured,
        "denoised": denoised,
        "background": background,
        "measured_uncertainty": measured_uncertainty,
        "fitted_uncertainty": fitted_uncertainty,
    }


def load_comparison_case(case, folder):
    x_array = read_array(folder, case["x_file"])
    measured_array = read_array(folder, case["measured_file"])
    nifty_background_array = read_array(folder, case["nifty_background_file"])
    nifty_uncertainty_array = read_array(folder, case["nifty_uncertainty_file"])
    nifty_peak_array = read_array(folder, case["nifty_peak_file"])


    x = get_x(x_array)
    measured = get_y(measured_array)
    nifty_background = get_y(nifty_background_array)
    nifty_uncertainty = get_y(nifty_uncertainty_array)
    gsas_background = np.asarray(case["gsas_background"], dtype=float)
    nifty_peak_field = get_y(nifty_peak_array)

    if not (
        len(x)
        == len(measured)
        == len(nifty_background)
        == len(nifty_uncertainty)
        == len(gsas_background)
    ):
        raise ValueError(
            f"Length mismatch for {case['label']}: "
            f"x={len(x)}, measured={len(measured)}, "
            f"NIFTy background={len(nifty_background)}, "
            f"NIFTy uncertainty={len(nifty_uncertainty)}, "
            f"GSAS-II background={len(gsas_background)}"
        )

    return dict(
        label=case["label"],
        kind=case["kind"],
        x=x,
        measured=measured,
        nifty_background=nifty_background,
        nifty_uncertainty=nifty_uncertainty,
        gsas_background=gsas_background,
        peaks_to_show=case["peaks_to_show"],
        nifty_peak_field=nifty_peak_field
    )

    
    
    
    
    