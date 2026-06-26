"""Validation checks for the NHANES BMI-diabetes analysis package."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["SEQN", "age", "sex", "race_ethnicity", "bmi", "diabetes", "diabetes_int"]


def validate_analysis_dataset(df: pd.DataFrame, out_dir: str | Path = "outputs") -> pd.DataFrame:
    """Run deterministic data-integrity checks and save an audit table."""
    checks = [
        {"check": "required_columns_present", "passed": all(col in df.columns for col in REQUIRED_COLUMNS), "detail": ", ".join(REQUIRED_COLUMNS)},
        {"check": "no_duplicate_seqn", "passed": not df["SEQN"].duplicated().any(), "detail": f"duplicates={int(df['SEQN'].duplicated().sum())}"},
        {"check": "adult_only", "passed": bool((df["age"] >= 18).all()), "detail": f"min_age={df['age'].min():.0f}"},
        {"check": "nonmissing_bmi", "passed": not df["bmi"].isna().any(), "detail": f"missing={int(df['bmi'].isna().sum())}"},
        {"check": "binary_diabetes", "passed": set(df["diabetes_int"].dropna().unique()).issubset({0, 1}), "detail": str(sorted(df["diabetes_int"].dropna().unique()))},
        {"check": "race_groups_nonempty", "passed": bool(df["race_ethnicity"].nunique() >= 2), "detail": f"groups={df['race_ethnicity'].nunique()}"},
    ]
    result = pd.DataFrame(checks)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    result.to_csv(Path(out_dir) / "data_validation_checks.csv", index=False)
    if not result["passed"].all():
        failed = result.loc[~result["passed"], "check"].tolist()
        raise ValueError(f"Data validation failed: {failed}")
    return result
