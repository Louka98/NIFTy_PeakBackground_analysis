
from collections import Counter
from fractions import Fraction
from itertools import product
import re
import shlex
import numpy as np
import paths

#same wavelengths as in NIFTy analysis in AA
NEUTRON_WAVELENGTH = 1.5485
XRAY_WAVELENGTH = 0.165
##-##


SILICON_B = 0.11548  # B_iso in AA 
MASSES = {"NaCl": 1.00, "MgCl2": 0.42, "KCl": 0.59}  # weights in gram


# These are the neutral-atom X-ray coefficients from GSAS-II atmdata.py
# f = sum(a * exp(-b*s*s)) + c, where s = Q / (4*pi)
FORM_FACTORS = { #atomic scattering faéctors: descibe how strongly each atom scatters x-rays as a f(Q)
    "Na": ([4.7626, 3.1736, 1.2674, 1.1128], [3.285, 8.8422, 0.3136, 129.424], 0.676),
    "Mg": ([5.4204, 2.1735, 1.2269, 2.3073], [2.8275, 79.2611, 0.3808, 7.1937], 0.8584),
    "Cl": ([11.4604, 7.1964, 6.2556, 1.6455], [0.0104, 1.1662, 18.5194, 47.7784], -9.5574),
    "K": ([8.2186, 7.4398, 1.0519, 0.8659], [12.7949, 0.7748, 213.187, 41.6841], 1.4228),
}
ATOMIC_MASS = {"Na": 22.98976928, "Mg": 24.305, "Cl": 35.45, "K": 39.0983, "Si": 28.085}


def number(value):
    # Here I remove the uncertainty written in brackets, for example 5.43(2)
    return float(value.split("(")[0])


def read_loop(lines, first_tag):
    start = next((i for i, line in enumerate(lines) if line.strip() == first_tag), None)
    if start is None:
        raise ValueError(f"Required CIF field is missing: {first_tag}")
    tags, values = [], []
    i = start
    while i < len(lines) and lines[i].strip().startswith("_"):
        tags.append(lines[i].strip())
        i += 1
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(("loop_", "_", "data_")):
            break
        if line and not line.startswith("#"):
            values.extend(shlex.split(line, comments=True))
        i += 1
    if len(values) % len(tags):
        raise ValueError(f"Cannot read the CIF loop starting at {first_tag}.")
    return [dict(zip(tags, values[i:i + len(tags)])) for i in range(0, len(values), len(tags))]


def symmetry_operation(text):
    # I separate each symmetry operation into a rotation and a translation
    rotation = np.zeros((3, 3), dtype=int)
    translation = np.zeros(3)
    for row, expression in enumerate(text.replace(" ", "").split(",")):
        for term in re.findall(r"[+-]?[^+-]+", expression):
            sign = -1 if term.startswith("-") else 1
            term = term.lstrip("+-")
            if term in ("x", "y", "z"):
                rotation[row, "xyz".index(term)] += sign
            else:
                translation[row] += sign * float(Fraction(term))
    return rotation, translation


def read_structure(filename, silicon=False):
    if not filename.is_file():
        raise FileNotFoundError(f"Missing {filename}. Run the showyourwork workflow with this CIF declared as an input.")
    lines = filename.read_text().splitlines()
    cell = {}
    for line in lines:
        if line.strip().startswith(("_cell_length_", "_cell_angle_")):
            key, value = shlex.split(line)[:2]
            cell[key] = number(value)

    # I use the cell lengths and angles to calculate Q for each hkl
    a, b, c = [cell[f"_cell_length_{axis}"] for axis in "abc"]
    alpha, beta, gamma = np.radians([cell[f"_cell_angle_{angle}"] for angle in ("alpha", "beta", "gamma")])
    metric = np.array([[a*a, a*b*np.cos(gamma), a*c*np.cos(beta)], [a*b*np.cos(gamma), b*b, b*c*np.cos(alpha)], [a*c*np.cos(beta), b*c*np.cos(alpha), c*c]])
    volume = np.sqrt(np.linalg.det(metric))
    tags = {line.strip() for line in lines}
    symmetry_tag = "_symmetry_equiv_pos_as_xyz" if "_symmetry_equiv_pos_as_xyz" in tags else "_space_group_symop_operation_xyz"
    operations = [symmetry_operation(row[symmetry_tag]) for row in read_loop(lines, symmetry_tag)]

    atoms = []
    for site in read_loop(lines, "_atom_site_label"):
        element = re.match(r"[A-Z][a-z]?", site.get("_atom_site_type_symbol", site["_atom_site_label"])).group()
        position = np.array([number(site[f"_atom_site_fract_{axis}"]) for axis in "xyz"])
        occupancy = number(site.get("_atom_site_occupancy", "1"))

        # In this MgCl2 file, 0.3333 and 0.6667 mean exactly 1/3 and 2/3
        if filename.name == "8103685MgCl.cif":
            for axis in (0, 1):
                fraction = float(Fraction(float(position[axis])).limit_denominator(3))
                if abs(position[axis] - fraction) < 0.00005:
                    position[axis] = fraction

        if silicon and SILICON_B is not None:
            b_iso = SILICON_B
        elif "_atom_site_U_iso_or_equiv" in site:
            b_iso = 8 * np.pi**2 * number(site["_atom_site_U_iso_or_equiv"])
        elif "_atom_site_B_iso_or_equiv" in site:
            b_iso = number(site["_atom_site_B_iso_or_equiv"])
        else:
            b_iso = 0.0  # I assume zero when it is missing, as in NaCl and KCl

        # I expand the independent sites and remove repeated positions
        positions = set()
        for rotation, translation in operations:
            point = np.round((rotation @ position + translation) % 1, 8) % 1
            positions.add(tuple(point))
        atoms.extend((element, np.array(point), occupancy, b_iso) for point in sorted(positions))
    return metric, volume, atoms, operations


def canonical_hkl(hkl, rotations):
    # I choose one hkl label for each equivalent family
    equivalents = set()
    for rotation in rotations:
        value = tuple(rotation.T @ hkl)
        equivalents.add(value)
        equivalents.add(tuple(-np.array(value)))
    positive = [h for h in equivalents if h[0] >= h[1] >= 0 and h[2] >= 0]
    return max(positive or list(equivalents))


def calculate_phase(filename, phase, wavelength, q_range, weight=1.0, neutron=False):
    metric, volume, atoms, operations = read_structure(filename, silicon=neutron)
    expected = {"NaCl": {"Na": 4, "Cl": 4}, "KCl": {"K": 4, "Cl": 4}, "MgCl2": {"Mg": 1, "Cl": 2}}
    # I use the Si structure as it is given in my CIF, not only diamond silicon.
    # For salts I still check the cell contents, so I dont mix up the phases.
    if phase == "Si":
        if not atoms or any(atom[0] != "Si" for atom in atoms):
            raise ValueError("The silicon CIF must contain only Si atoms.")
    elif dict(Counter(atom[0] for atom in atoms)) != expected[phase]:
        raise ValueError(f"Unexpected unit-cell contents for {phase}; check the CIF.")

    inverse_metric = np.linalg.inv(metric)
    cell_mass = sum(ATOMIC_MASS[element] * occupancy for element, _, occupancy, _ in atoms)
    scale = weight / (cell_mass * volume)
    rotations = list({tuple(rotation.ravel()): rotation for rotation, _ in operations}.values())
    bounds = np.ceil(q_range[1] * np.sqrt(np.diag(metric)) / (2 * np.pi)).astype(int)
    reflections = {}

    for indices in product(*[range(-bound, bound + 1) for bound in bounds]):
        hkl = np.array(indices)
        q = 2 * np.pi * np.sqrt(hkl @ inverse_metric @ hkl)
        if not q_range[0] <= q <= q_range[1] or q * wavelength >= 4 * np.pi:
            continue
        theta = np.arcsin(q * wavelength / (4 * np.pi))
        s2 = (q / (4 * np.pi))**2

        # I add the scattering from all atoms, including occupancy and B_iso
        structure_factor = 0j
        for element, position, occupancy, b_iso in atoms:
            if neutron:
                scattering = 4.149  # Coherent neutron scattering length of Si, fm
            else:
                aa, bb, cc = FORM_FACTORS[element]
                scattering = np.sum(np.array(aa) * np.exp(-np.array(bb) * s2)) + cc
            structure_factor += occupancy * scattering * np.exp(-b_iso * s2) * np.exp(2j * np.pi * (hkl @ position))
        intensity = abs(structure_factor)**2
        if intensity < 1e-12:
            continue

        # This converts the angular area to a Q area, for narrow peaks
        # For X-rays I keep the unpolarized powder approximation used before
        lorentz = 1 / (np.sin(theta)**2 * np.cos(theta))
        polarization = 1.0 if neutron else (1 + np.cos(2 * theta)**2) / 2
        jacobian = (2 * np.pi / wavelength) * np.cos(theta) * np.pi / 180
        area_q = scale * intensity * lorentz * polarization * jacobian

        # Equivalent reflections are already summed here, including multiplicity
        key = round(q, 8)
        if key not in reflections:
            reflections[key] = {"phase": phase, "q": q, "angle": np.degrees(2 * theta), "area": 0.0, "hkls": Counter()}
        reflections[key]["area"] += area_q
        reflections[key]["hkls"][canonical_hkl(hkl, rotations)] += 1
    return sorted(reflections.values(), key=lambda row: row["q"])


def save_areas(filename, rows, notes):
    # I normalize after mixing the phases, so all relative areas sums to 100
    total = sum(row["area"] for row in rows)
    if total <= 0:
        raise ValueError(f"No positive reference areas for {filename.name}.")
    with filename.open("w") as output:
        output.write("# Theoretical ideal-powder areas; narrow-peak conversion to Q, intensity ordinate unchanged.\n")
        output.write("# No absorption, texture, extinction, anomalous scattering or instrument corrections.\n")
        for note in notes:
            output.write(f"# {note}\n")
        output.write("# Q_A^-1 relative_area_percent phase hkl_families multiplicities two_theta_deg\n")
        for row in rows:
            families = sorted(row["hkls"], reverse=True)
            hkls = ";".join(",".join(map(str, hkl)) for hkl in families)
            multiplicities = ";".join(str(row["hkls"][hkl]) for hkl in families)
            row["relative"] = 100 * row["area"] / total
            output.write(f"{row['q']:.8f}\t{row['relative']:.8f}\t{row['phase']}\t{hkls}\t{multiplicities}\t{row['angle']:.8f}\n")
    print(f"Saved {filename}: {len(rows)} lines, total = {sum(row['relative'] for row in rows):.8f}%")


def main(kind="all"):
    # I calculate salts seperatly, so a wrong silicon CIF dont stop my X-ray results.
    if kind not in ("all", "synchrotron", "neutron"):
        raise ValueError("kind must be 'all', 'synchrotron' or 'neutron'.")
    folder = paths.data
    silicon, mixture = [], []

    if kind in ("all", "neutron"):
        silicon = calculate_phase(folder / "Si_COD.cif", "Si", NEUTRON_WAVELENGTH,
                                  (1.9, 7.8), neutron=True)
        # I dont force 11 reflections here becuase the CIF structure decides this.
        note = (f"Si B_iso={SILICON_B} A^2, user-supplied override."
                if SILICON_B is not None else "Silicon displacement read from CIF.")
        save_areas(folder / "Si_reference_areas_Q.dat", silicon, [
            f"Neutrons: wavelength={NEUTRON_WAVELENGTH} A. {note}",
            "Calculated from the supplied Si.cif: Fm-3m, a=3.34 A; NOT diamond silicon (Fd-3m).",
            "Use these assignments only if this phase is really present in the neutron sample.",
            f"Normalized over {len(silicon)} allowed reflections in 1.9 <= Q <= 7.8 A^-1.",
        ])

    if kind in ("all", "synchrotron"):
        files = {"NaCl": "2311042NaCl.cif", "MgCl2": "8103685MgCl.cif",
                 "KCl": "9008651KCl.cif"}
        for phase, filename in files.items():
            # I use the masses from my previous reference calculation.
            # These weights might not be same for all my measured salt mixtures.
            weight = MASSES[phase] / sum(MASSES.values())
            mixture.extend(calculate_phase(folder / filename, phase,
                                           XRAY_WAVELENGTH, (1.9, 8.6), weight=weight))
        mixture.sort(key=lambda row: row["q"])
        save_areas(folder / "salt_mixture_reference_areas_Q.dat", mixture, [
            f"X-rays: wavelength={XRAY_WAVELENGTH} A; neutral-atom form factors.",
            f"Assumed masses in g: {MASSES}.",
            "Ideal powder approximation: no preferred orientation, absorption or instrumental corrections.",
            "These are candidate reflection areas, not measured-scale calibrated intensities.",
        ])
    return silicon, mixture


if __name__ == "__main__":
    main()
