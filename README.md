# NHANES BMI, Race/Ethnicity, and Diabetes Risk

Complete public-data-only research package for evaluating linear and nonlinear associations between measured BMI and diabetes across race/ethnicity groups in US adults using CDC NHANES 2011-2018.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
python main.py
```

Alternatively, from the repository root:

```bash
make setup
make setup-analysis
make run
```

`requirements.txt` is offline-safe for smoke installation in restricted environments. `requirements-analysis.txt` contains the full scientific Python stack needed to execute the analysis.

The pipeline downloads required NHANES XPT files from CDC, caches them under `outputs/raw/`, merges components by `SEQN` with one-to-one validation, constructs the adult analytic cohort, validates exclusions and duplicates, fits logistic and restricted-cubic-spline models, and saves all outputs under `outputs/`.

## Key outputs

- `analysis_dataset.csv`
- `download_manifest.csv`
- `cohort_exclusions.csv`
- `data_validation_checks.csv`
- `table1_baseline_characteristics.csv`
- `table2_regression_results.csv`
- `table3_bmi_risk_thresholds.csv`
- `weighted_sensitivity_model4.csv`
- `model_secondary_checks.csv`
- `spline_predictions.csv`
- `figure1_cohort_flowchart.png`
- `figure2_prevalence_by_bmi_race.png`
- `figure3_nonlinear_risk_curves.png`
- `figure4_interaction_effects.png`
- `manuscript.md`
- `peer_review_self_audit.md`

## Modules

- `data_download.py`: automatic CDC NHANES downloads and provenance manifest.
- `data_cleaning.py`: SEQN merges, adult restriction, diabetes definition, duplicate checks, exclusions.
- `features.py`: deterministic model-ready feature construction.
- `validation.py`: reproducibility and data-integrity checks.
- `statistical_models.py`: four prespecified logistic regression models plus weighted sensitivity and diagnostics.
- `nonlinear_models.py`: restricted cubic spline model and risk-threshold table.
- `tables.py`: journal-style tables, manuscript, and self-audit.
- `figures.py`: grayscale-friendly 300 DPI publication figures.
- `main.py`: end-to-end runner.

## Important scientific caveat

The primary models are associational and cross-sectional. The package includes NHANES weights for sensitivity analysis, but high-impact journal submission should add complete survey-design inference using weights, strata, and PSUs, plus richer confounder and diabetes-definition sensitivity analyses.
