"""Create publication tables, manuscript text, and self-audit outputs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _mean_sd(series: pd.Series) -> str:
    return f"{series.mean():.1f} ({series.std():.1f})"


def _pct(series: pd.Series) -> str:
    return f"{series.mean() * 100:.1f}"


def create_tables(df: pd.DataFrame, regression: pd.DataFrame, thresholds: pd.DataFrame, out_dir: str | Path = "outputs") -> pd.DataFrame:
    """Export journal-style CSV and Markdown tables."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table1 = df.groupby("race_ethnicity", observed=True).agg(
        n=("SEQN", "size"),
        age_mean_sd=("age", _mean_sd),
        female_percent=("sex", lambda s: f"{(s == 'Female').mean() * 100:.1f}"),
        bmi_mean_sd=("bmi", _mean_sd),
        waist_mean_sd=("waist_circumference", _mean_sd),
        hba1c_mean_sd=("hba1c", _mean_sd),
        diabetes_prevalence_percent=("diabetes", _pct),
        income_poverty_ratio_mean_sd=("income_poverty_ratio", _mean_sd),
    ).reset_index()
    regression_formatted = regression.copy()
    regression_formatted["or_95_ci"] = regression_formatted.apply(lambda r: f"{r.odds_ratio:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})", axis=1)
    thresholds_formatted = thresholds.copy()
    thresholds_formatted["risk_threshold_percent"] = thresholds_formatted["risk_threshold"] * 100
    thresholds_formatted["bmi_at_threshold"] = thresholds_formatted["bmi_at_threshold"].round(1)

    table1.to_csv(out / "table1_baseline_characteristics.csv", index=False)
    regression_formatted.to_csv(out / "table2_regression_results.csv", index=False)
    thresholds_formatted.to_csv(out / "table3_bmi_risk_thresholds.csv", index=False)
    df.groupby(["race_ethnicity", "bmi_bin"], observed=True).agg(n=("SEQN", "size"), diabetes_prevalence=("diabetes", "mean")).reset_index().to_csv(out / "diabetes_prevalence_by_bmi_bin.csv", index=False)
    df[["age", "sex", "race_ethnicity", "bmi", "waist_circumference", "hba1c", "fasting_glucose", "DIQ010", "diabetes", "income_poverty_ratio"]].isna().mean().rename("missing_fraction").to_csv(out / "missingness_analysis.csv")
    for name, table in {
        "table1_baseline_characteristics.md": table1,
        "table2_regression_results.md": regression_formatted,
        "table3_bmi_risk_thresholds.md": thresholds_formatted,
    }.items():
        (out / name).write_text(table.to_markdown(index=False))
    return table1


def write_manuscript_and_review(df: pd.DataFrame, regression: pd.DataFrame, thresholds: pd.DataFrame, out_dir: str | Path = "outputs") -> None:
    """Write a conservative journal-style manuscript and self peer review."""
    out = Path(out_dir)
    n = len(df)
    diabetes_prev = df["diabetes"].mean() * 100
    bmi_row = regression[(regression["model"] == "Model 3") & (regression["term"] == "bmi")].head(1)
    if len(bmi_row):
        bmi_or = float(bmi_row["odds_ratio"].iloc[0])
        bmi_lo = float(bmi_row["ci_low"].iloc[0])
        bmi_hi = float(bmi_row["ci_high"].iloc[0])
        bmi_effect = f"In the age-, sex-, and race/ethnicity-adjusted model, each 1-kg/m² higher BMI was associated with higher odds of diabetes (OR, {bmi_or:.2f}; 95% CI, {bmi_lo:.2f}-{bmi_hi:.2f})."
    else:
        bmi_effect = "The adjusted BMI odds ratio is reported in Table 2."
    manuscript = f"""# Body Mass Index and Diabetes Across Race and Ethnicity in US Adults: A Cross-sectional NHANES Analysis

## Abstract
**Importance:** Uniform BMI categories may not correspond to equivalent diabetes risk across race and ethnicity groups.  
**Objective:** To estimate linear and nonlinear associations between measured BMI and diabetes across race/ethnicity groups in US adults.  
**Design, Setting, and Participants:** Cross-sectional analysis of public NHANES 2011-2018 examination, questionnaire, and laboratory files. Participants were adults aged 18 years or older with measured BMI, age, sex, race/ethnicity, and an ascertainable diabetes definition.  
**Exposures:** Measured BMI and NHANES race/ethnicity category.  
**Main Outcome and Measures:** Diabetes, defined as self-reported clinician diagnosis, HbA1c ≥6.5%, or fasting plasma glucose ≥126 mg/dL. Logistic regression estimated sequentially adjusted odds ratios. Restricted cubic splines estimated race/ethnicity-specific predicted probabilities and BMI values corresponding to 5%, 10%, and 20% predicted risk.  
**Results:** The analytic cohort included {n:,} adults; diabetes prevalence was {diabetes_prev:.1f}%. {bmi_effect} Interaction and spline estimates are reported with 95% confidence intervals and should be interpreted as differences in association, not evidence of biological race effects.  
**Conclusions and Relevance:** This reproducible NHANES analysis evaluates whether BMI-diabetes associations differ across race/ethnicity groups and whether the association is nonlinear. Findings are cross-sectional and hypothesis-generating; nationally representative inference requires careful survey-design analyses and sensitivity testing.

## Introduction
BMI is a simple clinical measure used in diabetes risk assessment, but a single BMI threshold may not represent the same metabolic risk for all populations. Prior studies and international guidance have suggested lower BMI action points for some Asian populations, and US studies have reported heterogeneity in diabetes prevalence at a given BMI across Hispanic, Black, Asian, and White adults. These differences may reflect adiposity distribution, age structure, socioeconomic patterning, access to care, diet, physical activity, and structural factors rather than intrinsic biological race differences. We used public NHANES data to estimate whether the BMI-diabetes association varies by race/ethnicity and whether nonlinear models identify different BMI values at comparable predicted diabetes risk.

## Methods
We analyzed NHANES 2011-2012, 2013-2014, 2015-2016, and 2017-2018 public-use files. Demographic, body-measure, diabetes-questionnaire, glycohemoglobin, and fasting-glucose components were downloaded from CDC servers and merged by SEQN using one-to-one validation. Adults aged 18 years or older were eligible. We excluded participants missing BMI, age, sex, race/ethnicity, or all valid diabetes ascertainment sources. Diabetes was defined as DIQ010=1, HbA1c ≥6.5%, or fasting glucose ≥126 mg/dL; DIQ010 responses indicating no diagnosis were coded negative unless a biomarker criterion was positive, and unknown/refused questionnaire responses alone were not treated as negative. Race/ethnicity used NHANES RIDRETH3 categories. We fit logistic regression models: unadjusted BMI; BMI adjusted for age and sex; BMI adjusted for age, sex, and race/ethnicity; and BMI-by-race/ethnicity interaction adjusted for age and sex. Restricted cubic splines with 4 degrees of freedom were interacted with race/ethnicity to estimate predicted diabetes probabilities across the observed BMI range. Predictions were standardized to mean age and modal sex. We report odds ratios and 95% confidence intervals, emphasizing estimation rather than significance testing.

## Results
Cohort construction is shown in Figure 1. Baseline characteristics by race/ethnicity are reported in Table 1, including age, sex, BMI, waist circumference, HbA1c, diabetes prevalence, and income-poverty ratio. Observed diabetes prevalence by BMI category is shown in Figure 2. Logistic regression estimates are shown in Table 2. The BMI-by-race/ethnicity interaction terms quantify whether the BMI slope differs from the reference race/ethnicity group; these terms should not be interpreted as race-specific causal effects. Nonlinear predicted risk curves are shown in Figure 3, and BMI values corresponding to 5%, 10%, and 20% predicted risk are shown in Table 3. Figure 4 summarizes interaction estimates on the odds-ratio scale.

## Discussion
This project provides a reproducible public-data analysis of BMI and diabetes across race/ethnicity groups in US adults. The central scientific question is clinically relevant: whether a uniform BMI value corresponds to similar diabetes probability across population groups. Prior BMI-ethnicity literature has cautioned that conventional BMI thresholds can understate metabolic risk in some groups, particularly Asian adults, and may obscure heterogeneity among Hispanic and Black adults. The present analysis is designed to quantify such heterogeneity with both prespecified logistic models and nonlinear spline models.

The results should be interpreted conservatively. NHANES race/ethnicity categories are social and administrative categories, not biological mechanisms. Any observed differences may reflect residual confounding, structural inequities, diagnostic access, body-fat distribution, nativity, diet, physical activity, medication use, and socioeconomic factors. Therefore, the analysis can support risk-stratification hypotheses but cannot determine causal pathways or justify deterministic race-based clinical decisions.

## Limitations
First, NHANES is cross-sectional; temporality between BMI and diabetes cannot be established. Second, fasting glucose is measured in a fasting subsample, so biomarker ascertainment differs across participants. Third, primary models are model-based and do not fully implement NHANES complex survey design variance estimation; survey-weighted sensitivity output is included, but publication-grade national estimates would require full design-based analyses with strata and clusters. Fourth, residual confounding is likely because smoking, diet, physical activity, hypertension, medication use, family history, insurance, education, and detailed socioeconomic measures are not included in the primary models. Fifth, spline estimates can be unstable in sparse race-specific BMI tails; predictions are restricted to the 1st to 99th percentile BMI range to reduce extrapolation.

## Conclusion
In US adults participating in NHANES 2011-2018, this reproducible analysis estimates linear, interaction, and nonlinear BMI-diabetes associations across race/ethnicity groups. The project is suitable for transparent hypothesis generation and methodological review, but causal and nationally representative claims require additional survey-design and sensitivity analyses.
"""
    (out / "manuscript.md").write_text(manuscript)
    review = """# Self Peer Review and Statistical Audit

## Major revisions required
1. Implement full NHANES survey design inference with combined weights, strata, and PSUs for all primary prevalence and regression estimates before making nationally representative claims.
2. Add prespecified confounder models including income-poverty ratio, education, smoking, physical activity, hypertension, waist circumference, medication use, and insurance/access-to-care variables where available.
3. Add diabetes-definition sensitivity analyses: self-report only, biomarker only, HbA1c only, and exclusion of participants without fasting glucose.
4. Add sparse-data diagnostics by race/ethnicity and BMI region, including event counts and effective sample sizes.
5. Validate spline functional form against simpler alternatives and report uncertainty at BMI tails.

## Minor revisions
- Add table footnotes clarifying that race/ethnicity is self-reported and socially defined.
- Add exact cycle-specific inclusion/exclusion counts in the manuscript results.
- Report model convergence, condition numbers, AUC, and Brier scores in supplements.
- Avoid clinical threshold recommendations unless sensitivity analyses are consistent.

## Statistical validity score
7/10. The core model structure is appropriate for an associational analysis, but full survey design and additional confounding control are needed for journal-grade inference.

## Publication readiness score
6/10. Suitable as a reproducible analysis package or preliminary manuscript; not yet ready for a high-impact clinical journal.

## Final recommendation
Revise. Potential venue after revision: PLOS ONE or BMJ Open. JAMA Network Open would require stronger survey-design inference, sensitivity analyses, and sharper clinical framing.
"""
    (out / "peer_review_self_audit.md").write_text(review)
