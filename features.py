"""Feature engineering helpers for NHANES BMI-diabetes analyses."""
from __future__ import annotations

import pandas as pd


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic model-ready variables without altering source columns."""
    out = df.copy()
    out["bmi_c"] = out["bmi"] - out["bmi"].mean()
    out["age_c"] = out["age"] - out["age"].mean()
    out["diabetes_int"] = out["diabetes"].astype(int)
    out["race_ethnicity"] = pd.Categorical(out["race_ethnicity"])
    out["sex"] = pd.Categorical(out["sex"])
    return out
