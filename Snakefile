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