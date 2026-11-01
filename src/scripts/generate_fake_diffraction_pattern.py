
import matplotlib.pyplot as plt
import numpy as np
from numpy.random import random
from scipy import interpolate
import os
import paths

# %%
numbins = 1000 # how many detector bins

# %%
def f(x):
    """Ideal function that we sample from -- "ground truth".
    """
    y = np.zeros_like(x)
    # we generate a diffraction pattern
    wl = 3.  # wavelength in AA to calculate scattering angles from Q
    peaklist = [
        [1.5, 2000.],  # [Q in AA-1, area]
        [2.0, 5000.],
        [2.5, 1000.],
        [3.0, 10000.],
        [3.5, 8000.],
        [4.0, 500.]
        ]
    # each peak is a Gaussian
    for Q, area in peaklist:
        sigma = 1. # peak width
        tth = 2. * np.arcsin(Q*wl / (4.*np.pi)) * 180./np.pi # peak position measured in two theta
        y += area * 1./np.sqrt(2.*np.pi*sigma**2) * np.exp(-(x-tth)**2 / (2.*sigma**2)) # Gaussian (area normalized) * peaklist_area
    # add some background
    y += 500. * np.exp(-(x / 100)**2)
    y += 50. * np.sin(x/10.)
    y += 500.
    return y




# draw a Poissonian sample from the ideal function f
rng = np.random.default_rng(seed=12345)
tth = np.linspace(start=10, stop=170, num=1000)
sample = rng.poisson(lam=f(tth))
std = np.sqrt(sample)  #poissonian error bars
#tbc
#np.savetxt("generated_diffraction_pattern.csv", np.column_stack((tth, sample, std)), delimiter=",", fmt=['%.3f', '%.u', '%.u'], header="two_theta,counts,std", comments='')

if __name__ == "__main__":
    rng = np.random.default_rng(seed=12345)
    tth = np.linspace(10, 170, 1000)
    sample = rng.poisson(lam=f(tth))
    std = np.sqrt(sample.astype(float))

    paths.data.mkdir(parents=True, exist_ok=True)
    np.savetxt(paths.data / "generated_diffraction_pattern.csv", np.column_stack((tth, sample, std)), delimiter=",", fmt=["%.10f", "%d", "%.10f"], header="two_theta,counts,std", comments="")

# %%
