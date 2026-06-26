"""Primary logistic regression models using statsmodels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import brier_score_loss, roc_auc_score

FORMULAS = {
    "Model 1": "diabetes_int ~ bmi",
    "Model 2": "diabetes_int ~ bmi + age + C(sex)",
    "Model 3": "diabetes_int ~ bmi + age + C(sex) + C(race_ethnicity)",
    "Model 4": "diabetes_int ~ bmi * C(race_ethnicity) + age + C(sex)",
}


def _or_table(name: str, model) -> list[dict[str, float | str]]:
    ci = model.conf_int()
    rows = []
    for term, beta in model.params.items():
        rows.append({
            "model": name,
            "term": term,
            "estimate_log_or": beta,
            "odds_ratio": np.exp(beta),
            "ci_low": np.exp(ci.loc[term, 0]),
            "ci_high": np.exp(ci.loc[term, 1]),
            "p_value": model.pvalues[term],
        })
    return rows


def fit_logistic_models(df: pd.DataFrame, out_dir: str | Path = "outputs"):
    """Fit prespecified logistic models and save inference/diagnostic tables."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = {name: smf.logit(formula, data=df).fit(disp=False, maxiter=300) for name, formula in FORMULAS.items()}
    rows: list[dict[str, float | str]] = []
    for name, model in models.items():
        rows.extend(_or_table(name, model))
    results = pd.DataFrame(rows)
    results.to_csv(out / "table2_regression_results.csv", index=False)

    y = df["diabetes_int"].to_numpy()
    checks = []
    for name, model in models.items():
        predicted = np.asarray(model.predict(df))
        checks.append({
            "model": name,
            "n_parameters": int(model.df_model + 1),
            "converged": bool(model.mle_retvals.get("converged", False)),
            "condition_number": float(np.linalg.cond(model.model.exog)),
            "auc": roc_auc_score(y, predicted),
            "brier_score": brier_score_loss(y, predicted),
            "min_predicted_risk": float(predicted.min()),
            "max_predicted_risk": float(predicted.max()),
        })
    pd.DataFrame(checks).to_csv(out / "model_secondary_checks.csv", index=False)

    weighted = smf.glm(FORMULAS[3], data=df, family=sm.families.Binomial(), freq_weights=df["combined_mec_weight"]).fit(cov_type="HC1")
    pd.DataFrame(_or_table("Model 4 weighted sensitivity", weighted)).to_csv(out / "weighted_sensitivity_model4.csv", index=False)
    return models, results
