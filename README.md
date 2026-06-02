# De Novo Corneal Reflex Loss in the ICU — Analysis Code

Reproducibility repository for the manuscript:

> **De Novo Corneal Reflex Loss After the First 48 Hours of ICU Admission and Hospital Mortality: A Retrospective Cohort Study**

## Data Access

This study uses MIMIC-IV version 3.1, a publicly available critical care database. MIMIC-IV is distributed by PhysioNet and requires credentialed access.

To obtain the data:
1. Complete the CITI "Data or Specimens Only Research" training
2. Sign the PhysioNet data use agreement
3. Download MIMIC-IV v3.1 from https://physionet.org/content/mimiciv/3.1/

Place the downloaded `hosp/` and `icu/` directories in a folder named `mimic-iv-3.1/` at the path specified in the scripts (or update the `MIMIC` variable in each script).

**The data are not included in this repository.** Patient-level data from MIMIC-IV must never be redistributed.

## Requirements

- Python 3.10+
- DuckDB 1.0+
- pandas
- numpy
- scipy
- scikit-learn
- matplotlib

Install with:
```
pip install -r requirements.txt
```

## Running the Analysis

Execute the scripts in order:

```bash
python code/01_build_cohort.py        # Build study cohort from MIMIC-IV
python code/02_feature_engineering.py  # Engineer covariates
python code/03_analysis.py            # Primary and sensitivity analyses
python code/04_figures.py             # Generate publication figures
python code/05_cox_and_revisions.py   # Time-varying exposure analysis
```

All intermediate data are saved as Parquet files in `output/intermediate/`. Final tables are in `output/tables/`, figures in `output/figures/`, and the results digest in `output/results_digest.json`.

## Output Files

- `output/tables/table1.csv` — Baseline characteristics (Table 1)
- `output/tables/table2_primary.csv` — Primary analysis results (Table 2)
- `output/tables/etable2_sensitivity.csv` — Sensitivity analysis results
- `output/tables/etable3_subgroups.csv` — Subgroup analysis results
- `output/figures/figure*.pdf` — Publication figures (600 DPI)
- `output/stats_digest.json` — All statistical results in machine-readable format

## License

MIT License. See LICENSE file.
