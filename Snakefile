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

rule peak_area_tables:
    output:
        synchrotron=expand(
            "src/tex/figures/synchrotron/{label}_peak_areas.tex",
            label=["1090", "2080", "5050", "8020"]
        ),
        neutron=expand(
            "src/tex/figures/neutron/{label}_peak_areas.tex",
            label=["sa", "s", "mcstas"]
        ),
        generated="src/tex/figures/genData/genData_peak_areas.tex"
    shell:
        "python src/scripts/main.py"