rule generate_fake_diffraction:
    input:
        generator="src/scripts/generate_fake_diffraction_pattern.py",
        paths="src/scripts/paths.py"
    output:
        "src/data/generated_diffraction_pattern.csv"
    conda:
        "environment.yml"
    shell:
        "python {input.generator}"

rule cif_reference_areas:
    input:
        generator="src/scripts/cif_refence_calc.py",
        paths="src/scripts/paths.py",
        silicon="src/data/Si_COD.cif",
        nacl="src/data/2311042NaCl.cif",
        mgcl2="src/data/8103685MgCl.cif",
        kcl="src/data/9008651KCl.cif"
    output:
        si_cif_area="src/data/Si_reference_areas_Q.dat",
        salts_cif_area="src/data/salt_mixture_reference_areas_Q.dat"
    conda:
        "environment.yml"
    shell:
        "python {input.generator:q}"



SALT = ["1090", "2080", "5050", "8020"]
SILICON = ["sa", "s", "mcstas"]
GSAS_SILICON = ["sa", "s"]

rule nifty_results:
    input:
        expand("src/data/inference_results_synchrotron_{i}.npz", i=SALT),
        "src/data/Silicon_anatoliy.npz",
        "src/data/Silicon_augmented.npz",
        "src/data/Avg_silicon_McStas.npz",
        "src/data/generated_fake_diff.npz",
        "src/data/SiliconStandard.dat",
        "src/data/augmented_silicon.dat",
        "src/data/Avg_Silicon_McStas.dat",
        "src/data/Fullprof_RA_Si.dat",
        "src/data/generated_diffraction_pattern.csv",
        "src/data/2311042NaCl.cif",
        "src/data/8103685MgCl.cif",
        "src/data/9008651KCl.cif",
        "src/data/Si_COD.cif"
    output:
        expand("src/tex/figures/synchrotron/{i}_peak_areas.tex", i=SALT),
        expand("src/tex/figures/synchrotron/{i}_final.pdf", i=SALT),
        expand("src/tex/figures/neutron/{i}_peak_areas.tex", i=SILICON),
        expand("src/tex/figures/neutron/{i}_final.pdf", i=SILICON),
        "src/tex/figures/genData/genData_peak_areas.tex",
        "src/tex/figures/genData/genData_final.pdf"
    shell:
        "python src/scripts/main.py"

rule gsas_results:
    input:
        rules.nifty_results.output,
        expand(
            "src/data/{name}.txt",
            name=[
                "bckg1090", "bckg2080", "bckg5050", "bckg8020",
                "gsas_augmented_silicon", "gsas_strandard_silicon"
            ]
        )
    output:
        expand("src/tex/figures/synchrotron_NIFTy_GSASII/{i}_peak_areas.tex", i=SALT),
        expand("src/tex/figures/synchrotron_NIFTy_GSASII/{i}_final.pdf", i=SALT),
        expand("src/tex/figures/synchrotron_NIFTy_GSASII/{i}_corrected.pdf", i=SALT),
        expand("src/tex/figures/neutron_NIFTy_GSASII/{i}_peak_areas.tex", i=GSAS_SILICON),
        expand("src/tex/figures/neutron_NIFTy_GSASII/{i}_final.pdf", i=GSAS_SILICON),
        expand("src/tex/figures/neutron_NIFTy_GSASII/{i}_corrected.pdf", i=GSAS_SILICON)
    shell:
        "python src/scripts/NIFTy_GSASII_main.py"