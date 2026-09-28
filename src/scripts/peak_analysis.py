import math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from data_io import *
from helper_functions import *
from plots import *





def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, diffraction_type):
    
    if diffraction_type == "synchrotron":    #Distinction needed to use appropriate peak windows for neutron and synchrotron data
            #synch
            window = 0.03
            sigma0 = 0.01
            gamma0 = 0.01
            
    else: 
        if diffraction_type == "neutron":        
            window = 0.2
            sigma0 = 0.01
            gamma0 = 0.01
        else:
            if diffraction_type == "generated":      
                    window = 0.2       # suitable for sigma ~ 1 Gaussian peaks
                    sigma0 = 1.0
                
            else: 
                raise ValueError(f"Unknown diffraction_type: {diffraction_type}")    
                
                  
   
    data = load_case_data(case, data_folder_name, data_kind) #load q,intensity, uncertainties, inferences of each sample/case
    
    x_measured = np.asarray(data["q"], dtype=float) #reads q and makes sure dtype is float
    y_measured = np.asarray(data["measured"] - data["background"], dtype=float) #reads measured intensity - inferred backrgound
    
    if diffraction_type != "generated":
       uncer_measured = np.asarray(data["measured_uncertainty"], dtype=float) #reads measured uncertainty of each intensity point

    x_fitted = np.asarray(data["q"], dtype=float) #q
    y_fitted = np.asarray(data["denoised"], dtype=float) #posterior mean of peak reconstruction
    uncer_fitted = np.asarray(data["fitted_uncertainty"], dtype=float) #posterior uncertainty of peak reconstruction
    if diffraction_type != "generated":
            peak_indices = get_peak_indices( #find peak indices based on fitted data
                q=x_fitted,
                y=y_fitted,
                data_kind=data_kind
            )
            
    measured_areas = []
    measured_sigma_areas = []
    fitted_areas = []
    fitted_sigma_areas = []
    
    fit_params_measured = []
    fit_params_fitted = []

    peak_numbers = []
    peak_centers = []


    dx_measured = x_measured[1] - x_measured[0]
    dx_fitted = x_fitted[1] - x_fitted[0]
    if diffraction_type == "generated":    #mask g ? the problem is: why dont we create a mask fit it with gauss then propagate the uncertainty?
        generated_peak_centers = np.array([
        1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        for i, x_peak in enumerate(generated_peak_centers):

            try:
                #generated/input peak
                A_g, popt_g, y_fit_g, x_g = fit_gaussian_peak(
                    x_measured,
                    y_measured,
                    x_peak,
                    window,
                    sigma0
                )
                #reconstructed peak
                A_f, popt_f, y_fit_f, x_f = fit_gaussian_peak(
                    x_fitted,
                    y_fitted,
                    x_peak,
                    window,
                    sigma0
                )
                #select NIFTy uncertainties corresponding to this peak region
                mask_f = (x_fitted >= x_peak - window) & (x_fitted <= x_peak + window)
                s_f = uncer_fitted[mask_f]

                #propagate NIFTy pointwise uncertainties to an area uncertainty
                sA_f = area_uncertainty_mc(x_f, y_f, s_f, gaussian_area, popt_f, ([0, x_peak-window/3, 1e-6, -np.inf], [np.inf, x_peak+window/3, window, np.inf]))
     
                measured_areas.append(A_g)
                fitted_areas.append(A_f)
                fitted_sigma_areas.append(sA_f)

                peak_numbers.append(i + 1)
                peak_centers.append(popt_g[1])
                

            except (RuntimeError, ValueError):
                continue
        
    else: 
        for i, p in enumerate(peak_indices): #iterates over all peak indices
            x_peak = x_measured[p] #extracts peak center

            mask_m = (x_measured >= x_peak - window) & (x_measured <= x_peak + window) #mask for the measured peak region wih window size
            mask_f = (x_fitted >= x_peak - window) & (x_fitted <= x_peak + window) #mask for the inferred peak region in the window size

            x_m = x_measured[mask_m] #extracts the x values of the measured peak region
            y_m = y_measured[mask_m] #extracts the y values of the measured peak region
            s_m = uncer_measured[mask_m] #extracts the uncertainty values of the measured peak region

            x_f = x_fitted[mask_f] #extracts the x values of the inferred peak region
            y_f = y_fitted[mask_f] #extracts the y values of the inferred peak region
            s_f = uncer_fitted[mask_f] #extracts the uncertainty values of the inferred peak region

            if len(x_m) < 5 or len(x_f) < 5: #peaks with less than 5 dp are excluded from further analysis
                continue
            #curve_fit() is used from scipy to fit the voigt_profile() to the peak region
            #curve_fit() has the following parameters: the function to fit, the x values, the y values, the initial guess for the parameters, and the bounds for the parameters
            base_m = np.median(y_m) #fit of constant baseline to the measured peak region
            base_f = np.median(y_f) #fit of constant baseline to the inferred peak region

            A0_m = max(np.max(y_m) - base_m, 1e-12) #peak amplitude
            A0_f = max(np.max(y_f) - base_f, 1e-12) 

            p0_m = [A0_m, x_peak, sigma0, gamma0, base_m] 
            p0_f = [A0_f, x_peak, sigma0, gamma0, base_f]

            lb_m = [0.0, x_peak - window / 3, dx_measured * 1e-3, dx_measured * 1e-3, -np.inf] #lowerbounds
            ub_m = [np.inf, x_peak + window / 3, window, window, np.inf] #upperbounds

            lb_f = [0.0, x_peak - window / 3, dx_fitted * 1e-3, dx_fitted * 1e-3, -np.inf]
            ub_f = [np.inf, x_peak + window / 3, window, window, np.inf]
    
            try: #fitting happen for both measured and inferred peak regions:
                popt_m, pcov_m = curve_fit(
                    voigt,
                    x_m,
                    y_m,
                    p0=p0_m,
                    bounds=(lb_m, ub_m),
                    maxfev=50000
                )

                popt_f, pcov_f = curve_fit(
                    voigt,
                    x_f,
                    y_f,
                    p0=p0_f,
                    bounds=(lb_f, ub_f),
                    maxfev=50000
                )
                # use parameters of optimization to calculated y values for both measured and inferred peak regions
                y_fit_m = voigt(x_m, *popt_m) 
                y_fit_f = voigt(x_f, *popt_f)
                #Applies the trapezoidal function 
                #it takes y (from which subtracts the baseline value (popt[-1]) and x values of the same window to calculate the area under the curve
            # A_m = np.trapz(y_fit_m - popt_m[-1], x_m) # calculates measured peak area; - popt_m[-1] removes any background residuals if any
            # A_f = np.trapz(y_fit_f - popt_f[-1], x_f)  # calculates fitted peak area; - popt_f[-1] removes any background residuals if any
            
                A_m = popt_m[0]
                A_f = popt_f[0]
            
            #  sA_m = trapezoid_area_uncertainty(x_m, s_m) #propagates uncertainties of each I to calculate the area uncertainty 
            # sA_f = trapezoid_area_uncertainty(x_f, s_f) 
                sA_m = area_uncertainty_mc(
                    x_m, y_m, s_m, voigt, p0_m, (lb_m, ub_m)
                )

                sA_f = area_uncertainty_mc(
                    x_f, y_f, s_f, voigt, p0_f, (lb_f, ub_f)
                )
                
                measured_areas.append(A_m)
                measured_sigma_areas.append(sA_m)
                fitted_areas.append(A_f)
                fitted_sigma_areas.append(sA_f)

                fit_params_measured.append({
                    "peak_number": i + 1,
                    "x": x_m,
                    "y": y_m,
                    "sigma": s_m,
                    "fit": y_fit_m,
                    "popt": popt_m
                })

                fit_params_fitted.append({
                    "peak_number": i + 1,
                    "x": x_f,
                    "y": y_f,
                    "sigma": s_f,
                    "fit": y_fit_f,
                    "popt": popt_f
                })

                peak_numbers.append(i + 1)
                peak_centers.append(x_peak)

            except (RuntimeError, ValueError):
                continue
    # print("Detected peaks:", len(peak_indices))
    # print("Fitted peaks:", [d["peak_number"] for d in fit_params_measured])
    # print("Requested peaks:", peaks_to_show)
    measured_areas = np.array(measured_areas)
    fitted_areas = np.array(fitted_areas)
    if diffraction_type != "generated":
       measured_sigma_areas = np.array(measured_sigma_areas)
       measured_rel, measured_rel_sigma = relative_areas_with_uncertainty(
                measured_areas,
                measured_sigma_areas
                )

    else:
        if diffraction_type == "generated":
            measured_rel = relative_areas(measured_areas)
    fitted_sigma_areas = np.array(fitted_sigma_areas)        
            
    fitted_rel, fitted_rel_sigma = relative_areas_with_uncertainty(
        fitted_areas,
        fitted_sigma_areas
    )
    #verify if they all sum up to 100:
    # print("Sum measured relative intensities:", np.sum(measured_rel)) 
    # print("Sum reconstructed relative intensities:", np.sum(fitted_rel))
    
    
    ####------------ Errors quantification ---------####
    
    if diffraction_type == "generated":
       
        generated_areas = np.asarray(measured_areas)
        fitted_areas = np.asarray(fitted_areas)
        fitted_sigma_areas = np.asarray(fitted_sigma_areas)

        #relative areas

        fitted_rel, fitted_rel_sigma = relative_areas_with_uncertainty(
            fitted_areas,
            fitted_sigma_areas
        )

        #difference between reconstructed and generated areas
        delta = fitted_areas - generated_areas

        #generated areas are treated as exact  so uncertainty comes only from reconstructed areas
        sigma_delta = fitted_sigma_areas

        z = delta / sigma_delta

        df_pub = pd.DataFrame({

            "Peak": [f"${p}$" for p in peak_numbers],

            "q (Å⁻¹)": [
                f"${x:.2f}$"
                for x in peak_centers
            ],
            r"$A_{\mathrm{generated}}$": [
                f"${a:.2f}$"
                for a in generated_areas
            ],

            rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}_A$": [
                format_with_uncertainty(a, u)
                for a, u in zip(fitted_areas, fitted_sigma_areas)
            ],

            r"$A_{\mathrm{generated}}^{\mathrm{rel}}$ (\%)": [
                f"${a:.2f}$"
                for a in measured_rel
            ],

            rf"$A_{{\mathrm{{rec}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (\%)": [
                format_with_uncertainty(a, u)
                for a, u in zip(fitted_rel, fitted_rel_sigma)
            ],

            rf"$\Delta A {pm} {sigma}$": [
                format_with_uncertainty(d, u)
                for d, u in zip(np.abs(delta), sigma_delta)
            ],

            r"$z$": [
                f"${x:.2f}$"
                for x in z
            ]
        })

    
    else:    
        delta = fitted_areas - measured_areas #discrepancies between measured and fitted areas
        sigma_delta = np.sqrt(measured_sigma_areas**2 + fitted_sigma_areas**2) #uncertainty of the discrepancies
        z = delta / sigma_delta #normalized deviation

        delta = np.array([  #return just 0.00 if the original result is -0.00
            abs(v) if f"{v:.2f}" == "-0.00" else v
            for v in delta
        ])

        pm = r"\pm"
        sigma = r"\sigma"
    
        df_pub = pd.DataFrame({
            "Peak": [f"${p}$" for p in peak_numbers],

            "q (Å⁻¹)": [
                f"${x:.2f}$"
                for x in peak_centers
            ],

            rf"$A_{{\mathrm{{meas}}}} {pm} {sigma}_A$": [
                format_with_uncertainty(a, u)
                for a, u in zip(measured_areas, measured_sigma_areas)
            ],

            rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}_A$": [
                format_with_uncertainty(a, u)
                for a, u in zip(fitted_areas, fitted_sigma_areas)
            ],

            rf"$A_{{\mathrm{{meas}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (%)": [
                format_with_uncertainty(a, u)
                for a, u in zip(measured_rel, measured_rel_sigma)
            ],

            rf"$A_{{\mathrm{{rec}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (%)": [
                format_with_uncertainty(a, u)
                for a, u in zip(fitted_rel, fitted_rel_sigma)
            ],

            rf"$\Delta A {pm} {sigma}$": [
                format_with_uncertainty(d, u)
                for d, u in zip(np.abs(delta), sigma_delta)
            ],

            r"$z$": [
                f"${x:.2f}$"
                for x in z
            ]
        })
        
    if diffraction_type == "neutron":
        fullprof_areas = np.array([ 3445.1,
                            3816.1,
                            2869.0,
                            1079.9,
                            1855.6,
                            3138.4,
                            1992.0,
                            1421.3,
                            2783.3,
                            3138.7,
                            1801.2], dtype=float)

        fullprof_sigma_areas = np.array([
                33.628,
                18.887,
                17.123,
                13.581,
                15.363,
                17.165,
                3.848,
                np.sqrt(11.543 **2 + 14.812**2),
                17.690,
                19.799,
                20.376], dtype=float)

        if len(fullprof_areas) != len(peak_numbers):
            raise ValueError(
                f"Number of FullProf peaks ({len(fullprof_areas)}) "
                f"does not match number of fitted neutron peaks ({len(peak_numbers)})."
            )

        #calculate relative FullProf intensities and their uncertainties
        fullprof_rel, fullprof_rel_sigma = relative_areas_with_uncertainty(
            fullprof_areas,
            fullprof_sigma_areas
        )

        #add FullProf absolute integrated intensity
        df_pub[
            rf"$A_{{\mathrm{{FullProf}}}} {pm} {sigma}_A$"] = [ format_with_uncertainty(a, u) for a, u in zip(fullprof_areas, fullprof_sigma_areas)]

        #add FullProf relative integrated intensity
        df_pub[
            rf"$A_{{\mathrm{{FullProf}}}}^{{\mathrm{{rel}}}} {pm} {sigma}$ (\%)"] = [
            format_with_uncertainty(a, u)
            for a, u in zip(fullprof_rel, fullprof_rel_sigma)]
            
        
        
    #Plot        
    fig = subplots(fit_params_measured, fit_params_fitted, peaks_to_show)
    return df_pub, fig
