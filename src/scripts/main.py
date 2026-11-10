import sys
import webbrowser
import html
import os
import numpy as np
import paths
from data_io import load_case_data, load_npz_case, unzipp_synchrotron
from peak_analysis import analyze_signal, save_latex_table, save_table_image
from plots import make_plot


# I keep this false becuase the corrected data contains only peaks, not the total signal.
NPZ_CONTAINS_TOTAL = False


# Here I define where my data and the generated figures are saved.

data_folder = paths.data

synchrotron_data_folder = "synchrotron_results"

synchrotron_output_folder = paths.figures / "synchrotron"

neutron_output_folder = paths.figures / "neutron"

genData_output_folder = paths.figures / "genData"

# I keep my checking images outside the tex folder, so Overleaf dont get them.
# This folder is inside my project and I can push it to GitHub if I want.
review_folder = paths.root / "review_outputs"


def write_review_index(items):
    # I make one page for all my results, so I dont open 24 browser tabs.
    # Here I link the full plot and show the peak plots and my area tables.
    review_folder.mkdir(parents=True, exist_ok=True)
    sections = []
    for kind, label, full_html, peak_png, table_png in items:
        full_link = html.escape(os.path.relpath(full_html, review_folder), quote=True)
        peak_link = html.escape(os.path.relpath(peak_png, review_folder), quote=True)
        table_link = html.escape(os.path.relpath(table_png, review_folder), quote=True)
        title = html.escape(f"{kind}: {label}")
        sections.append(f"""<details open>
          <summary>{title}</summary>
          <p><a href="{full_link}" target="_blank">Open interactive full diffraction pattern</a></p>
          <h3>Selected peak regions</h3><a href="{peak_link}" target="_blank"><img src="{peak_link}" alt="Selected peak fits for {title}"></a>
          <h3>Peak-area table (for my review only)</h3><a href="{table_link}" target="_blank"><img src="{table_link}" alt="Area table for {title}"></a>
        </details>""")
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
    <title>NIFTy figures and peak tables — review</title>
    <style>body{font-family:Arial,sans-serif;max-width:1500px;margin:2rem auto;padding:0 1rem;color:#222}
    details{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1.5rem 0}
    summary{font-size:1.3rem;font-weight:bold;cursor:pointer}
    img{display:block;max-width:100%;height:auto;border:1px solid #eee}
    h3{margin-top:1.5rem}a{color:#07598d}</style></head><body>
    <h1>NIFTy analysis — my review figures</h1>
    <p>Open the full Plotly figures with the links. The PNG tables are for checking my numbers,
    not for Overleaf. The LaTeX tables are saved separately in src/tex/figures.</p>
    """ + "\n".join(sections) + "</body></html>"
    index = review_folder / "index.html"
    index.write_text(page, encoding="utf-8")
    return index

# I open the HTML plots when I run this script in my terminal.
# In showyourwork I only save them, so no browser is opened there.
OPEN_FIGURES = False



def load_inference(npz_name, measured_name, wavelength, delimiter=None, skiprows=0):
    # Here I load the peaks and background that I already inferred with NIFTy.
    # I also check which uncertainty arrays was saved in the npz file.
    settings = {
        "npz_file": data_folder / npz_name,
        "measured_file": data_folder / measured_name,
        "wavelength": wavelength,
        "delimiter": delimiter,
        "skiprows": skiprows,
    }
    data = load_npz_case(settings)

    with np.load(settings["npz_file"]) as saved:
        if "peak_mean_rate" in saved and "peak_std_rate" in saved:
            data["denoised"] = np.asarray(saved["peak_mean_rate"], dtype=float)
            data["fitted_uncertainty"] = np.asarray(saved["peak_std_rate"], dtype=float)
            data["total_uncertainty"] = (
                np.asarray(saved["total_std_rate"], dtype=float)
                if "total_std_rate" in saved else None
            )
        elif NPZ_CONTAINS_TOTAL:
            data["total_uncertainty"] = data["fitted_uncertainty"]
            data["denoised"] = data["denoised"] - data["background"]
            data["fitted_uncertainty"] = None
        else:
            data["total_uncertainty"] = (
                np.asarray(saved["total_std_rate"], dtype=float)
                if "total_std_rate" in saved else None
            )

    return data



def load_synchrotron_npz(case):
    # I read the observed pattern and thier errors from the measured file.
    # The new npz contain my NIFTy peak, background, and posterior uncertainties.
    folder = data_folder / synchrotron_data_folder
    original = np.loadtxt(folder / case["measured_file"])
    q_file = np.loadtxt(folder / case["q_file"])
    q = q_file if q_file.ndim == 1 else q_file[:, 0]
    data = {
        "q": np.asarray(q, dtype=float),
        "measured": original[:, 1],
        "measured_uncertainty": original[:, 2],
    }
    filename = data_folder / case["npz_file"]
    with np.load(filename) as saved:
        # I check the grid so I dont mix two different diffraction patterns.
        if "data_x" in saved and (
            saved["data_x"].shape != original[:, 0].shape or
            not np.allclose(saved["data_x"], original[:, 0], rtol=0, atol=5.1e-4)
        ):
            raise ValueError(f"{filename}: diffraction angle grid does not match the measured file")

        peak_key = "peak_mean_rate" if "peak_mean_rate" in saved else "posterior_mean_rate"
        std_key = "peak_std_rate" if "peak_std_rate" in saved else "posterior_std_rate"
        needed = [peak_key, std_key, "background_mean_rate", "background_std_rate"]
        missing = [key for key in needed if key not in saved]
        if missing:
            raise ValueError(f"{filename}: missing {missing}. Available arrays: {saved.files}")

        for key, field in [
            (peak_key, "denoised"),
            (std_key, "fitted_uncertainty"),
            ("background_mean_rate", "background"),
            ("background_std_rate", "background_uncertainty"),
        ]:
            data[field] = np.asarray(saved[key], dtype=float)
            if data[field].shape != data["q"].shape:
                raise ValueError(f"{filename}: {key} has a different number of points")
        data["total_uncertainty"] = (
            np.asarray(saved["total_std_rate"], dtype=float)
            if "total_std_rate" in saved else None
        )
    return data


def run_case(case, kind, output_folder, review_items):
    # Here I make the plots only for NIFTy, I dont compare to other softwares here.
    # I keep the measured signal and the fitted peak data for the same pattern.
    print(f"[{kind}: {case['label']}] Reading data and fitting peaks...", flush=True)
    folder = synchrotron_data_folder if kind == "synchrotron" else None
    data = load_synchrotron_npz(case) if kind == "synchrotron" else case

    table, peak_figure = analyze_signal(
        case={**data, **case},
        data_folder_name=folder,
        data_kind=kind,
        peaks_to_show=case["peaks_to_show"],
        diffraction_type=kind,
    )

    full_figure = make_plot(
        label=case["label"],
        q=data["q"],
        measured=data["measured"],
        denoised=data["denoised"],
        uncertainty=data["fitted_uncertainty"],
        background=data["background"],
        output_folder=output_folder,
        background_uncertainty=data.get("background_uncertainty"),
        total_uncertainty=data.get("total_uncertainty"),
        peak_annotations=table.attrs["peak_annotations"],
    )

    # I save the publication figure as PDF, and a PNG for checking it myself.
    peak_figure.savefig(
        output_folder / f"{case['label']}_peak_validation.pdf",
        bbox_inches="tight",
        dpi=600,
    )
    peak_preview = review_folder / "peak_regions" / kind / f"{case['label']}_peak_validation.png"
    peak_preview.parent.mkdir(parents=True, exist_ok=True)
    peak_figure.savefig(peak_preview, bbox_inches="tight", dpi=160)

    save_latex_table(table, output_folder / f"{case['label']}_peak_areas.tex")

    # I save the numeric areas and all Q differences so I can check hkl later.
    import pandas as pd
    pd.DataFrame(table.attrs["numeric_results"]).to_csv(
        output_folder / f"{case['label']}_peak_areas.csv", index=False
    )
    (output_folder / f"{case['label']}_peak_areas_notes.txt").write_text(
        table.attrs["uncertainty_note"] + "\n", encoding="utf-8"
    )

    # I save the table PNG in my GitHub review folder, not in the Overleaf figures.
    table_image_path = review_folder / "area_tables" / kind / f"{case['label']}_peak_areas.png"
    save_table_image(table, table_image_path, f"{case['label']}: Gaussian peak areas")
    table.attrs["table_image"] = str(table_image_path)

    # I keep a review page updated after every pattern, also if a later one fails.
    full_html = output_folder / f"{case['label']}_final.html"
    review_items.append((kind, case["label"], full_html, peak_preview, table_image_path))
    index = write_review_index(review_items)
    print(f"[{kind}: {case['label']}] Full pattern: {full_html.resolve()}", flush=True)
    print(f"[{kind}: {case['label']}] Peak plots:   {peak_preview.resolve()}", flush=True)
    print(f"[{kind}: {case['label']}] Area image:   {table_image_path.resolve()}", flush=True)
    print(f"[{kind}: {case['label']}] LaTeX table:  {(output_folder / (case['label'] + '_peak_areas.tex')).resolve()}", flush=True)
    print(f"Review page: {index.resolve()}", flush=True)
    return table, full_figure, peak_figure


synchrotron_cases = [
    {
        "label": "1090",
        "npz_file": "inference_results_synchrotron_1090.npz",
        "q_file": "q1090.dat",
        "measured_file": "10S1+90Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_10salts_90background.dat",
        "background_file": "background_mean1090.dat",
        "fitted_uncertainty_file": "I_U1090.dat",
        "peaks_to_show": [1, 13],
    },
    {
        "label": "2080",
        "npz_file": "inference_results_synchrotron_2080.npz",
        "q_file": "q2080.dat",
        "measured_file": "20S1+80Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_20salts_80background.dat",
        "background_file": "background_mean2080.dat",
        "fitted_uncertainty_file": "I_U2080.dat",
        "peaks_to_show": [3, 5],
    },
    {
        "label": "5050",
        "npz_file": "inference_results_synchrotron_5050.npz",
        "q_file": "q5050.dat",
        "measured_file": "50S1+50Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_50salts_50background.dat",
        "background_file": "background_mean5050.dat",
        "fitted_uncertainty_file": "I_U5050.dat",
        "peaks_to_show": [2, 8],
    },
    {
        "label": "8020",
        "npz_file": "inference_results_synchrotron_8020.npz",
        "q_file": "q8020.dat",
        "measured_file": "80S1+20Background.integrated.subtracted_bkg.corr.2th.xye",
        "denoised_file": "Denoised_data_80salts_20background.dat",
        "background_file": "background_mean8020.dat",
        "fitted_uncertainty_file": "I_U8020.dat",
        "peaks_to_show": [2, 13],
    },
]



def main():
    print("Starting my NIFTy peak and background analysis...", flush=True)
    print(f"Output folder: {paths.figures.resolve()}", flush=True)
    unzipp_synchrotron(data_folder / "synchrotron_results.zip", data_folder)
    review_items = []

    synchrotron_figures = {}
    synchrotron_tables = {}
    synchrotron_peak_figures = {}
    for case in synchrotron_cases:
        table, full_figure, peak_figure = run_case(case, "synchrotron", synchrotron_output_folder, review_items)
        synchrotron_figures[case["label"]] = full_figure
        synchrotron_tables[case["label"]] = table
        synchrotron_peak_figures[case["label"]] = peak_figure

    data_sa = load_inference("Silicon_anatoliy.npz", "SiliconStandard.dat", 1.5485)
    data_s = load_inference("Silicon_augmented.npz", "augmented_silicon.dat", 1.5485)
    data_mcstas = load_inference("Avg_silicon_McStas.npz", "Avg_Silicon_McStas.dat", 1.5485)
    data_gen = load_inference(
        "generated_fake_diff.npz",
        "generated_diffraction_pattern.csv",
        3.0,
        delimiter=",",
        skiprows=1,
    )
    fullprof_relative = 100 * np.loadtxt(data_folder / "Fullprof_RA_Si.dat", comments="#", ndmin=1)

    neutron_cases = [
        {**data_sa, "label": "sa", "peaks_to_show": [1, 11], "fullprof_relative": fullprof_relative},
        {**data_s, "label": "s", "peaks_to_show": [2, 5]},
        {**data_mcstas, "label": "mcstas", "peaks_to_show": [3, 7]},
    ]
    neutron_figures, neutron_tables, neutron_peak_figures = {}, {}, {}
    for case in neutron_cases:
        table, full_figure, peak_figure = run_case(case, "neutron", neutron_output_folder, review_items)
        neutron_figures[case["label"]] = full_figure
        neutron_tables[case["label"]] = table
        neutron_peak_figures[case["label"]] = peak_figure

    generated_gaussian_peaks = [{**data_gen, "label": "genData", "wavelength": 3.0, "peaks_to_show": [3, 4]}]
    genData_figures, genData_tables, genData_peak_figures = {}, {}, {}
    for case in generated_gaussian_peaks:
        table, full_figure, peak_figure = run_case(case, "generated", genData_output_folder, review_items)
        genData_figures[case["label"]] = full_figure
        genData_tables[case["label"]] = table
        genData_peak_figures[case["label"]] = peak_figure

    print("Finished all NIFTy datasets. All plots and tables are saved.", flush=True)
    index = review_folder / "index.html"
    print(f"See my peak plots and table images here: {index.resolve()}", flush=True)
    if OPEN_FIGURES:
        if not webbrowser.open(index.resolve().as_uri()):
            print("Browser didnt open; open the review index yourself.", flush=True)
    return {
        "synchrotron_tables": synchrotron_tables,
        "synchrotron_figures": synchrotron_figures,
        "synchrotron_peak_figures": synchrotron_peak_figures,
        "neutron_tables": neutron_tables,
        "neutron_figures": neutron_figures,
        "neutron_peak_figures": neutron_peak_figures,
        "generated_tables": genData_tables,
        "generated_figures": genData_figures,
        "generated_peak_figures": genData_peak_figures,
    }


if __name__ == "__main__":
    # In my terminal I open the one review page with all figures and tables.
    # I use --no-show in the automated build, so it never asks for Enter.
    if "--show" in sys.argv and "--no-show" in sys.argv:
        raise SystemExit("Use either --show or --no-show, not both.")
    OPEN_FIGURES = "--show" in sys.argv or (sys.stdout.isatty() and "--no-show" not in sys.argv)
    results = main()
