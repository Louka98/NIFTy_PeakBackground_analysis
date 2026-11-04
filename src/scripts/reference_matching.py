"""I match the fitted diffraction peaks to the CIF predicted reflections."""
from pathlib import Path
import numpy as np
import paths


def read_reference(kind):
    # I use the tables made by cif_refence_calc.py, so I dont repeat the CIF maths.
    filename = "salt_mixture_reference_areas_Q.dat" if kind == "synchrotron" else "Si_reference_areas_Q.dat"
    path = paths.data / filename
    if not path.is_file():
        # I calculate the reference only when its not saved yet.
        from cif_refence_calc import main as calculate_cif_reference
        calculate_cif_reference(kind=kind)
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


def generated_reference():
    # This is the known synthetic generator. There isnt any hkl for fake peaks.
    wavelength = 3.0
    theta = np.linspace(10.0, 170.0, 1000)
    q = 4 * np.pi * np.sin(np.radians(theta / 2)) / wavelength
    centers = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    angular_areas = [2000., 5000., 1000., 10000., 8000., 500.]
    rows = []
    for center, area in zip(centers, angular_areas):
        angle = 2 * np.degrees(np.arcsin(center * wavelength / (4 * np.pi)))
        # I integrate the true input peak in Q, not its area in 2theta.
        y = area / np.sqrt(2 * np.pi) * np.exp(-0.5 * (theta - angle)**2)
        rows.append({"q": center, "relative": np.trapz(y, q),
                     "phase": "synthetic", "hkls": "N/A"})
    total = sum(r["relative"] for r in rows)
    for row in rows:
        row["relative"] *= 100 / total
    return rows


def match_reflections(centers, kind, windows):
    # I only assign candidates if the Q distance is small enough.
    # A group of overlapping calculated reflections stays a blend, not one false hkl.
    refs = generated_reference() if kind == "generated" else read_reference(kind)
    centers = np.asarray(centers)
    windows = np.asarray(windows)
    tol = 0.02 if kind == "synchrotron" else 0.06
    assigned = [[] for _ in centers]
    for ref in refs:
        index = int(np.argmin(np.abs(centers - ref["q"])))
        if abs(centers[index] - ref["q"]) <= min(float(windows[index]), tol):
            assigned[index].append(ref)

    results = []
    for center, group in zip(centers, assigned):
        if not group:
            results.append({"hkl": "unmatched", "phase": "--", "status": "unmatched",
                            "q_ref": np.nan, "area_ref": np.nan, "dq": np.nan})
            continue
        group.sort(key=lambda ref: ref["q"])
        phase = "; ".join(sorted(set(ref["phase"] for ref in group)))
        names = "; ".join(
            "N/A (synthetic)" if ref["phase"] == "synthetic"
            else f"{ref['phase']}({ref['hkls'].replace(';', ' / ')})"
            for ref in group
        )
        weight = sum(ref["relative"] for ref in group)
        q_ref = sum(ref["q"] * ref["relative"] for ref in group) / weight
        results.append({"hkl": names, "phase": phase,
                        "status": "blend" if len(group) > 1 else "candidate",
                        "q_ref": q_ref, "area_ref": weight, "dq": center - q_ref})
    return results
