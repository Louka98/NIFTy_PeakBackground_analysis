import math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from data_io import *
from helper_functions import *


def analyze_signal(case, data_folder_name, data_kind, peaks_to_show, synchrotron):
    
    if synchrotron:    #Distinction needed to use appropriate peak windows for neutron and synchrotron data
            #synch
            window = 0.03
            sigma0 = 0.01
            gamma0 = 0.01
            
    else:        
         #neutron
            window = 0.2
            sigma0 = 0.01
            gamma0 = 0.01
    
   
    data = load_case_data(case, data_folder_name, data_kind) #load q,intensity, uncertainties, inferences of each sample/case

    x_measured = np.asarray(data["q"], dtype=float) #reads q and makes sure dtype is float
    y_measured = np.asarray(data["measured"] - data["background"], dtype=float) #reads measured intensity - inferred backrgound
    uncer_measured = np.asarray(data["measured_uncertainty"], dtype=float) #reads measured uncertainty of each intensity point

    x_fitted = np.asarray(data["q"], dtype=float) #q
    y_fitted = np.asarray(data["denoised"], dtype=float) #posterior mean of peak reconstruction
    uncer_fitted = np.asarray(data["fitted_uncertainty"], dtype=float) #posterior uncertainty of peak reconstruction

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
            popt_m, _ = curve_fit(
                voigt,
                x_m,
                y_m,
                p0=p0_m,
                bounds=(lb_m, ub_m),
                maxfev=50000
            )

            popt_f, _ = curve_fit(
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
            A_m = np.trapz(y_fit_m - popt_m[-1], x_m) # calculates measured peak area; - popt_m[-1] removes any background residuals if any
            A_f = np.trapz(y_fit_f - popt_f[-1], x_f)  # calculates fitted peak area; - popt_f[-1] removes any background residuals if any

            sA_m = trapezoid_area_uncertainty(x_m, s_m) #propagates uncertainties of each I to calculate the area uncertainty 
            sA_f = trapezoid_area_uncertainty(x_f, s_f) 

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
    measured_sigma_areas = np.array(measured_sigma_areas)
    fitted_sigma_areas = np.array(fitted_sigma_areas)
    ####------------ Errors quantification ---------####
    delta = fitted_areas - measured_areas #discrepancies between measured and fitted areas
    sigma_delta = np.sqrt(measured_sigma_areas**2 + fitted_sigma_areas**2) #uncertainty of the discrepancies
    z = delta / sigma_delta #normalized deviation

    delta = np.array([  #return just 0.00 if the original result is -0.00
        abs(v) if f"{v:.2f}" == "-0.00" else v
        for v in delta
    ])

    pm = r"\pm"
    sigma = r"\sigma"
    #building a pandas dataframe to store the results of the analysis 
    df_pub = pd.DataFrame({
        "Peak": [f"${p}$" for p in peak_numbers],
        "q (Å⁻¹)": [f"${x:.1f}$" for x in peak_centers],

        rf"$A_{{\mathrm{{meas}}}} {pm} {sigma}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(measured_areas, measured_sigma_areas)
        ],

        rf"$A_{{\mathrm{{rec}}}} {pm} {sigma}$": [
            format_with_uncertainty(a, u)
            for a, u in zip(fitted_areas, fitted_sigma_areas)
        ],

        rf"$\Delta {pm} {sigma}$": [
            format_with_uncertainty(d, u)
            for d, u in zip(np.abs(delta), sigma_delta)
        ],

        r"$z$": [f"${x:.2f}$" for x in z]
    })
    #starts the subplots of chosen subpeaks
    fig, ax = plt.subplots(
        2 * len(peaks_to_show),
        2,
        figsize=(9, 5.5 * len(peaks_to_show))  ####### tb changed
    )

    if len(peaks_to_show) == 1:
        ax = np.array([ax])

    for i, peak_no in enumerate(peaks_to_show):
        idx_plot = next(
            (j for j, d in enumerate(fit_params_measured)
             if d["peak_number"] == peak_no),
            None
        )

        if idx_plot is None:
            print(f"Peak #{peak_no} was not successfully fitted.")
            continue

        d_m = fit_params_measured[idx_plot]
        d_f = fit_params_fitted[idx_plot]

        residual_m = d_m["y"] - d_m["fit"] #Calculates residual of measured peak region 
        residual_f = d_f["y"] - d_f["fit"]  #calculates ,, ,,of fitted ,, ,, 

        r0 = 2 * i  #organizes subplots; 1st column
        r1 = r0 + 1 #2nd column subplot
        

        
        
        ax[r0, 0].plot(d_m["x"], d_m["fit"], lw=2, color="C1", label="Voigt fit") #voigt fit
        ax[r0, 0].axhline(d_m["popt"][-1], ls="--", lw=1, color="C0", label="Baseline")  #fitted background c
        ax[r0, 0].errorbar(d_m["x"], d_m["y"], yerr=d_m["sigma"], fmt="o", ms=4, color="C0", label="Measured data") #measured data
        ax[r0, 0].set_title(f"Measured peak {peak_no}")
        ax[r0, 0].text(0.02, 0.95, f"({chr(97 + 4*i)})", transform=ax[r0, 0].transAxes, va="top")

        if i == 0:
            ax[r0, 0].legend(fontsize=8)
            
        ax[r0, 1].fill_between(
        d_f["x"],
        d_f["y"] - d_f["sigma"],
        d_f["y"] + d_f["sigma"],
        alpha=0.25,
        label="Posterior uncertainty"
         )       #corrected , from df["fit"] to df["y"] to show the uncertainty of the posterior mean, not the fit   

        ax[r0, 1].plot(d_f["x"], d_f["fit"], lw=2, color="C1", label="Voigt fit") #voigt fit
        ax[r0, 1].axhline(d_f["popt"][-1], ls="--", lw=1, color="C0", label="Baseline") #background
        ax[r0, 1].errorbar(d_f["x"], d_f["y"], yerr=d_f["sigma"], fmt="o", ms=4, color="C0", label="Denoised data") #denoised data/posterior mean
        ax[r0, 1].set_title(f"Reconstructed peak {peak_no}")
        ax[r0, 1].text(0.02, 0.95, f"({chr(98 + 4*i)})", transform=ax[r0, 1].transAxes, va="top")

        if i == 0:
            ax[r0, 1].legend(fontsize=8)
        #residuals goes to the 2nd row
        ax[r1, 0].axhline(0, ls="--", lw=1, color="C0") 
        ax[r1, 0].plot(d_m["x"], residual_m, "o-", ms=3, color="C0")
        ax[r1, 0].set_title(f"Residuals: measured peak {peak_no}")
        ax[r1, 0].set_xlabel("q (Å$^{-1}$)")
        ax[r1, 0].set_ylabel("Data - fit")
        ax[r1, 0].text(0.02, 0.95, f"({chr(99 + 4*i)})", transform=ax[r1, 0].transAxes, va="top")

        ax[r1, 1].axhline(0, ls="--", lw=1, color="C0")
        ax[r1, 1].plot(d_f["x"], residual_f, "o-", ms=3, color="C0")
        ax[r1, 1].set_title(f"Residuals: reconstructed peak {peak_no}")
        ax[r1, 1].set_xlabel("q (Å$^{-1}$)")
        ax[r1, 1].set_ylabel("Data - fit")
        ax[r1, 1].text(0.02, 0.95, f"({chr(100 + 4*i)})", transform=ax[r1, 1].transAxes, va="top")

    fig.tight_layout()
    plt.show()

    return df_pub, fig
