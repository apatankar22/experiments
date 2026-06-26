"""Restricted-cubic-spline BMI models and risk thresholds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _first_crossing(x: np.ndarray, y: np.ndarray, target: float) -> float:
    """Linearly interpolate the first BMI value where predicted risk reaches target."""
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    above = np.flatnonzero(y_sorted >= target)
    if len(above) == 0:
        return float("nan")
    idx = int(above[0])
    if idx == 0:
        return float(x_sorted[0])
    x0, x1 = x_sorted[idx - 1], x_sorted[idx]
    y0, y1 = y_sorted[idx - 1], y_sorted[idx]
    if y1 == y0:
        return float(x1)
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))


def fit_spline_model(df: pd.DataFrame, out_dir: str | Path = "outputs"):
    """Fit BMI restricted cubic spline interactions and save predictions."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lower = float(max(15.0, df["bmi"].quantile(0.01)))
    upper = float(min(55.0, df["bmi"].quantile(0.99)))
    model = smf.logit("diabetes_int ~ cr(bmi, df=4) * C(race_ethnicity) + age + C(sex)", data=df).fit(disp=False, maxiter=500)
    bmi_grid = np.linspace(lower, upper, 201)
    ref_age = float(df["age"].mean())
    ref_sex = str(df["sex"].mode().iat[0])
    races = sorted(str(race) for race in df["race_ethnicity"].dropna().unique())
    pred_rows = []
    for race in races:
        new_data = pd.DataFrame({"bmi": bmi_grid, "age": ref_age, "sex": ref_sex, "race_ethnicity": race})
        sf = model.get_prediction(new_data).summary_frame(alpha=0.05)
        pred_rows.append(pd.DataFrame({
            "race_ethnicity": race,
            "bmi": bmi_grid,
            "risk": sf["predicted"].to_numpy(),
            "risk_low": sf["ci_lower"].to_numpy(),
            "risk_high": sf["ci_upper"].to_numpy(),
            "standardized_age": ref_age,
            "standardized_sex": ref_sex,
        }))
    predictions = pd.concat(pred_rows, ignore_index=True)
    thresholds = []
    for race, group in predictions.groupby("race_ethnicity"):
        x = group["bmi"].to_numpy()
        y = group["risk"].to_numpy()
        observed = df.loc[df["race_ethnicity"].astype(str).eq(race), "bmi"]
        for target in [0.05, 0.10, 0.20]:
            thresholds.append({
                "race_ethnicity": race,
                "risk_threshold": target,
                "bmi_at_threshold": _first_crossing(x, y, target),
                "observed_bmi_p01": float(observed.quantile(0.01)),
                "observed_bmi_p99": float(observed.quantile(0.99)),
            })
    predictions.to_csv(out / "spline_predictions.csv", index=False)
    threshold_table = pd.DataFrame(thresholds)
    threshold_table.to_csv(out / "table3_bmi_risk_thresholds.csv", index=False)
    pd.DataFrame({"diagnostic": ["spline_bmi_grid_lower", "spline_bmi_grid_upper", "converged"], "value": [lower, upper, bool(model.mle_retvals.get("converged", False))]}).to_csv(out / "spline_model_diagnostics.csv", index=False)
    return model, predictions, threshold_table
