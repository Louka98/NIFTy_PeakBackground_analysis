"""I match the fitted diffraction peaks to the CIF predicted reflections."""
from pathlib import Path
import numpy as np
import paths


def read_reference(kind):
    #tables already made by cif_refence_calc.py
    filename = "salt_mixture_reference_areas_Q.dat" if kind == "synchrotron" else "Si_reference_areas_Q.dat"
    path = paths.data / filename
    if not path.is_file():
        #Calculates the reference only when its not saved yet
        from cif_refence_calc import main as calculate_cif_reference
        calculate_cif_reference(kind=kind) #returns theoritical reflections using cif files
    if not path.is_file():
        raise FileNotFoundError(f"Missing CIF reference: {path}")
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"Unexpected CIF reference row in {path}: {line}")
        rows.append({"q": float(parts[0]), "relative": float(parts[1]),
                     "phase": parts[2], "hkls": parts[3]})
    if not rows:
        raise ValueError(f"No reference peaks in {path}")
    return rows





def match_reflections(centers, kind, windows):
    #Here we only assign candidates if the Q distance is small enough
    # A group of overlapping calculated reflections arnt false hkl
    refs =   read_reference(kind)  #here there are Q poqitions and their hkl indices
    #print(refs) 
    #pront(centers, windows)
    centers = np.asarray(centers) 
    windows = np.asarray(windows)
    #allow 0.02 AA to Synchrotron and 0.06 AA to Neutron. If the difference is larger than this; we dont assign any hkl to that peak..
    #these tresholds are different to account for the tinny peaks in X ray data and broader peaks in neutron data.
    tol = 0.02 if kind == "synchrotron" else 0.06 #sets maximum allowed Q difference
    assigned = [[] for _ in centers] 
    for ref in refs:
        index = int(np.argmin(np.abs(centers - ref["q"]))) #checks for the closest peak to the calculated Q position
        if abs(centers[index] - ref["q"]) <= min(float(windows[index]), tol): #check if difference is acceptable
            assigned[index].append(ref)

    results = []
    for center, group in zip(centers, assigned): #loops through measured peaks and their matches
        if not group: #if no match is found, we assign unmatched to that peak
            results.append({"hkl": "unmatched", "phase": "--", "status": "unmatched",
                            "q_ref": np.nan, "area_ref": np.nan, "dq": np.nan})
            continue
        group.sort(key=lambda ref: ref["q"]) #sorts reflections by Qs and collect their phase names example: NaCl, Kcl etc
        phase = "; ".join(sorted(set(ref["phase"] for ref in group))) #
        #creates hkl labels for all matched reflections
        names = "; ".join( "N/A (synthetic)" if ref["phase"] == "synthetic" else f"{ref['phase']}({ref['hkls'].replace(';', ' / ')})" for ref in group)
        weight = sum(ref["relative"] for ref in group) 
        q_ref = sum(ref["q"] * ref["relative"] for ref in group) / weight
        #saves results
        results.append({"hkl": names, "phase": phase, "status": "blend" if len(group) > 1 else "candidate", "q_ref": q_ref, "area_ref": weight, "dq": center - q_ref})
    return results
