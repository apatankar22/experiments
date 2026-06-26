"""Merge NHANES components and construct the adult analytic cohort."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_download import CYCLES, download_nhanes, load_component

RACE_MAP = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other/Multi-Racial",
}
SEX_MAP = {1: "Male", 2: "Female"}
BMI_BINS = [0, 18.5, 25, 30, 35, 40, np.inf]
BMI_BIN_LABELS = ["<18.5", "18.5-24.9", "25.0-29.9", "30.0-34.9", "35.0-39.9", ">=40"]


def _keep(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[[col for col in cols if col in df.columns]].copy()


def _assert_unique(df: pd.DataFrame, name: str) -> None:
    duplicated = int(df["SEQN"].duplicated().sum())
    if duplicated:
        raise ValueError(f"{name} contains {duplicated} duplicate SEQN values before merge")


def _diabetes_from_sources(df: pd.DataFrame) -> pd.Series:
    """Return diabetes status, preserving missingness when no valid source exists."""
    self_report = df["DIQ010"].where(df["DIQ010"].isin([1, 2]))
    self_report_positive = self_report.eq(1)
    hba1c_positive = df["LBXGH"].ge(6.5)
    glucose_positive = df["LBXGLU"].ge(126)
    any_positive = self_report_positive | hba1c_positive | glucose_positive
    any_valid = self_report.notna() | df["LBXGH"].notna() | df["LBXGLU"].notna()
    return any_positive.where(any_valid, np.nan).astype(float)


def build_analysis_dataset(base_dir: str | Path = "outputs") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, merge, clean, and save the NHANES adult analytic cohort."""
    download_nhanes(base_dir)
    frames: list[pd.DataFrame] = []
    exclusion_rows: list[dict[str, int | str]] = []
    for cycle in CYCLES:
        demo = _keep(load_component(cycle, "demo", base_dir), ["SEQN", "cycle", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "INDFMPIR", "DMDEDUC2"])
        bmx = _keep(load_component(cycle, "body", base_dir), ["SEQN", "BMXBMI", "BMXWAIST"])
        diq = _keep(load_component(cycle, "diabetes_q", base_dir), ["SEQN", "DIQ010", "DIQ050"])
        ghb = _keep(load_component(cycle, "glycohemoglobin", base_dir), ["SEQN", "LBXGH"])
        glu = _keep(load_component(cycle, "fasting_glucose", base_dir), ["SEQN", "LBXGLU", "WTSAF2YR"])
        for name, component_df in {"demo": demo, "body": bmx, "diabetes_q": diq, "glycohemoglobin": ghb, "fasting_glucose": glu}.items():
            _assert_unique(component_df, f"{cycle} {name}")
        merged = demo.merge(bmx, on="SEQN", how="left", validate="one_to_one")
        merged = merged.merge(diq, on="SEQN", how="left", validate="one_to_one")
        merged = merged.merge(ghb, on="SEQN", how="left", validate="one_to_one")
        merged = merged.merge(glu, on="SEQN", how="left", validate="one_to_one")
        merged["diabetes"] = _diabetes_from_sources(merged)
        n_all = len(merged)
        adult = merged[merged["RIDAGEYR"] >= 18].copy()
        n_adult = len(adult)
        complete = adult.dropna(subset=["BMXBMI", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "diabetes"]).copy()
        exclusion_rows.append({
            "cycle": cycle,
            "examined_all_ages": n_all,
            "excluded_age_under_18": n_all - n_adult,
            "adults": n_adult,
            "excluded_missing_bmi": int(adult["BMXBMI"].isna().sum()),
            "excluded_missing_diabetes_definition": int(adult["diabetes"].isna().sum()),
            "excluded_missing_age_sex_race": int(adult[["RIDAGEYR", "RIAGENDR", "RIDRETH3"]].isna().any(axis=1).sum()),
            "excluded_missing_core_total": n_adult - len(complete),
            "analytic_n": len(complete),
        })
        frames.append(complete)
    data = pd.concat(frames, ignore_index=True)
    if data["SEQN"].duplicated().any():
        duplicated = int(data["SEQN"].duplicated().sum())
        raise ValueError(f"Analytic cohort contains {duplicated} duplicate SEQN values")
    data = data.rename(columns={
        "RIDAGEYR": "age",
        "RIAGENDR": "sex_code",
        "RIDRETH3": "race_code",
        "BMXBMI": "bmi",
        "BMXWAIST": "waist_circumference",
        "LBXGH": "hba1c",
        "LBXGLU": "fasting_glucose",
        "INDFMPIR": "income_poverty_ratio",
        "DMDEDUC2": "education_code",
    })
    data["sex"] = data["sex_code"].map(SEX_MAP)
    data["race_ethnicity"] = data["race_code"].map(RACE_MAP).fillna("Unknown")
    data["bmi_bin"] = pd.cut(data["bmi"], BMI_BINS, labels=BMI_BIN_LABELS, right=False)
    data["combined_mec_weight"] = data["WTMEC2YR"] / len(CYCLES)
    data["combined_fasting_weight"] = data["WTSAF2YR"] / len(CYCLES)
    out = Path(base_dir)
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "analysis_dataset.csv", index=False)
    exclusions = pd.DataFrame(exclusion_rows)
    exclusions.to_csv(out / "cohort_exclusions.csv", index=False)
    return data, exclusions


if __name__ == "__main__":
    build_analysis_dataset()
