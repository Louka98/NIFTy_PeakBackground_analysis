import os
import math
import zipfile
from decimal import Decimal, ROUND_HALF_UP
import matplotlib
#matplotlib.use("MacOSX")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import voigt_profile

import paths


####---- Reading data ----####

def unzipp_synchrotron(synchrotron_zip, data_folder):
    with zipfile.ZipFile(synchrotron_zip, "r") as zf:
         zf.extractall(data_folder)

def unzipp_neutron(neutron_zip, data_folder):
      with zipfile.ZipFile(neutron_zip, "r") as zf:
           zf.extractall(data_folder)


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


def get_synchrotron_measured_uncertainty(measured_array):

    measured_array = np.asarray(measured_array)

    if measured_array.ndim != 2 or measured_array.shape[1] < 3: #checks for file strcuture
        raise ValueError(
            "Synchrotron measured uncertainty expected in column 2 "
        )

    return measured_array[:, 2].astype(float)   #uncertainty is expected to be in the 2nd column (after 0 and 1 columns) 


def get_peak_indices(q, y, data_kind): #we search for peak indices in both neutron and xrds to be able to calculate the areas of these peak regions
    q = np.asarray(q, dtype=float) # makes sure dtype is float
    y = np.asarray(y, dtype=float)

    if data_kind == "synchrotron":
        peaks, properties = find_peaks(
            y,
            prominence=0.01 * np.max(y),
            distance=10
        )  #expects peaks to appear with minimum a distance of 10 between each other and with a prominence of 1% of the maximum intensity value in the diffraction pattern

        peaks = peaks[(q[peaks] >= 1.9) & (q[peaks] <= 8.6)]  #we select the scattering vector range of interest in AA
        return peaks

    elif data_kind == "neutron":
        peaks, properties = find_peaks(
            y,
            prominence=0.05 * np.max(y),
            distance=10
        )

        return peaks

    else:   #accepts either neutron or synchrotron data but can be adjusted
        raise ValueError(f"Unknown data_kind: {data_kind}")


def load_case_data(case, data_folder_name, data_kind): #read all files stored in Zenodo from the unzipped folder above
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
        raise ValueError(f"Unknown data_kind: {data_kind}")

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



    
    
    
    
    