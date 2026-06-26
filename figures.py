"""Publication-quality matplotlib figures for the NHANES analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})
LINE_STYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]


def create_figures(df: pd.DataFrame, exclusions: pd.DataFrame, predictions: pd.DataFrame, regression: pd.DataFrame, out_dir: str | Path = "outputs") -> None:
    """Create four journal-ready, grayscale-friendly figures at 300 DPI."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    totals = exclusions.sum(numeric_only=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.axis("off")
    labels = [
        f"NHANES examined participants\nN={int(totals.examined_all_ages):,}",
        f"Adults aged ≥18 years\nN={int(totals.adults):,}",
        f"Complete analytic cohort\nN={int(totals.analytic_n):,}",
    ]
    for y_pos, label in zip([0.82, 0.52, 0.22], labels):
        ax.text(0.5, y_pos, label, ha="center", va="center", bbox={"boxstyle": "round", "fc": "white", "ec": "black"})
    ax.annotate("", xy=(0.5, 0.60), xytext=(0.5, 0.74), arrowprops={"arrowstyle": "->", "color": "black"})
    ax.annotate("", xy=(0.5, 0.30), xytext=(0.5, 0.44), arrowprops={"arrowstyle": "->", "color": "black"})
    ax.text(0.72, 0.67, f"Excluded <18 y: {int(totals.excluded_age_under_18):,}", ha="left")
    ax.text(0.72, 0.39, f"Missing BMI: {int(totals.excluded_missing_bmi):,}", ha="left")
    ax.text(0.72, 0.33, f"Missing diabetes definition: {int(totals.excluded_missing_diabetes_definition):,}", ha="left")
    fig.savefig(out / "figure1_cohort_flowchart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    prevalence = df.groupby(["race_ethnicity", "bmi_bin"], observed=True).agg(n=("SEQN", "size"), prevalence=("diabetes", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for idx, (race, group) in enumerate(prevalence.groupby("race_ethnicity", sort=True)):
        ax.plot(group["bmi_bin"].astype(str), group["prevalence"] * 100, color="black", linestyle=LINE_STYLES[idx % len(LINE_STYLES)], marker="o", markersize=3.5, label=race)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Observed diabetes prevalence, %")
    ax.set_xlabel("Measured BMI category, kg/m²")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, fontsize=7, ncols=2)
    fig.savefig(out / "figure2_prevalence_by_bmi_race.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for idx, (race, group) in enumerate(predictions.groupby("race_ethnicity", sort=True)):
        x = group["bmi"].to_numpy()
        y = group["risk"].to_numpy() * 100
        lo = group["risk_low"].to_numpy() * 100
        hi = group["risk_high"].to_numpy() * 100
        ax.plot(x, y, color="black", linestyle=LINE_STYLES[idx % len(LINE_STYLES)], label=race)
        ax.fill_between(x, lo, hi, color="black", alpha=0.05)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Measured BMI, kg/m²")
    ax.set_ylabel("Predicted diabetes probability, %")
    ax.legend(frameon=False, fontsize=7, ncols=2)
    fig.savefig(out / "figure3_nonlinear_risk_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    interaction = regression[regression["model"].eq("Model 4") & regression["term"].str.contains("bmi:C", regex=False)].copy()
    interaction["label"] = interaction["term"].str.replace("bmi:C(race_ethnicity)[T.", "", regex=False).str.replace("]", "", regex=False)
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.42 * max(len(interaction), 1))))
    y_pos = np.arange(len(interaction))
    ax.errorbar(interaction["odds_ratio"], y_pos, xerr=[interaction["odds_ratio"] - interaction["ci_low"], interaction["ci_high"] - interaction["odds_ratio"]], fmt="o", color="black", ecolor="black", capsize=3)
    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos, interaction["label"])
    ax.set_xlabel("Ratio of BMI odds ratios vs reference race/ethnicity")
    fig.savefig(out / "figure4_interaction_effects.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
