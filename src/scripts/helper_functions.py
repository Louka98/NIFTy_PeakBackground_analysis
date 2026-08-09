import math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy.special import voigt_profile
from scipy.signal import find_peaks


 
 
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
 
 
def voigt(x, A, x0, sigma, gamma, c):
    return A * voigt_profile(x - x0, sigma, gamma) + c #voigt_profile is normalized by he area and equals to 1 

def trapezoid_area_uncertainty(x, uncer):
    x = np.asarray(x, dtype=float)
    uncer = np.asarray(uncer, dtype=float) #single uncertainties of each intensity point

    w = np.zeros_like(x)   #weights vector for trapezoidal integration
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])

    return np.sqrt(np.sum((w * uncer) ** 2)) #uncertainty propagation of trapezoidal integration

def _round_half_up(x, ndigits=0):
    x_dec = Decimal(str(x)) #converts the string (x) into a decimal object/floating point
    if ndigits >= 0: 
        quant = Decimal("1e-" + str(ndigits)) #rounding precision
    else:
        quant = Decimal("1e" + str(-ndigits))
    return x_dec.quantize(quant, rounding=ROUND_HALF_UP) #quantize takes the number of digits after the comma into account for an up rounding

def format_with_uncertainty(value, uncertainty):


    value = float(value)
    uncertainty = abs(float(uncertainty))

    exponent = math.floor(math.log10(uncertainty)) #Calculates log10() and apply floor() to find the power of 10 that allows to find this number
    scaled = uncertainty / (10 ** exponent) 
    first_digit = int(scaled)

    sig_figs = 2 if first_digit in (1, 2) else 1
    decimals = -exponent + (sig_figs - 1) # computes the number of decimal places needed to keep the desired significant figures


    rounded_unc = _round_half_up(uncertainty, decimals) # Rounds the uncertainty to the computed number of decimal places
    rounded_val = _round_half_up(value, decimals)

    if decimals > 0:
        val_str = f"{rounded_val:.{decimals}f}"  # Formats the rounded value with exactly 'decimals' digits after the decimal point.

        unc_str = f"{rounded_unc:.{decimals}f}" #formats uncertainty with exactly 'decimals' digits after the decimal point
    else:
        val_str = f"{rounded_val:.0f}" #formats the rounded value with no digits after the decimal point
        unc_str = f"{rounded_unc:.0f}"

    return f"${val_str} \\pm {unc_str}$" 