"""End-to-end reproducible NHANES BMI-diabetes race/ethnicity analysis."""
from __future__ import annotations
from pathlib import Path
from data_cleaning import build_analysis_dataset
from features import add_model_features
from statistical_models import fit_logistic_models
from nonlinear_models import fit_spline_model
from tables import create_tables, write_manuscript_and_review
from figures import create_figures
from validation import validate_analysis_dataset


def main(out_dir: str = "outputs"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df, exclusions = build_analysis_dataset(out_dir)
    df = add_model_features(df)
    df.to_csv(Path(out_dir) / "analysis_dataset.csv", index=False)
    validate_analysis_dataset(df, out_dir)
    models, regression = fit_logistic_models(df, out_dir)
    spline_model, preds, thresholds = fit_spline_model(df, out_dir)
    create_tables(df, regression, thresholds, out_dir)
    create_figures(df, exclusions, preds, regression, out_dir)
    write_manuscript_and_review(df, regression, thresholds, out_dir)
    print(f"Complete. Outputs saved to {Path(out_dir).resolve()}")


if __name__ == "__main__":
    main()
