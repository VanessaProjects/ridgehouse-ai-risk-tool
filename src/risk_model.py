"""
risk_model.py

Rule-based risk scoring for the Ridgehouse AI Investment Risk Tool.

Every threshold used here is imported from config.py, which documents its
source (Ridgehouse Companies' Investment Approach Q&A, June 3, 2026). This
keeps the scoring logic itself free of hard-coded business rules -- it only
answers "how do these numbers compare to Ridgehouse's stated criteria,"
not "what are Ridgehouse's criteria."

Each property receives:
    - risk_score (0-100)
    - risk_category ("Low Risk" / "Medium Risk" / "High Risk")
    - risk_explanation (plain-language reasons behind the score)

This explanation layer is the tool's core explainability mechanism: every
score is fully auditable back to a specific, named threshold, rather than
being a black-box model output.
"""

from __future__ import annotations
import pandas as pd
from config import (
    DSCR_MIN, DSCR_CAUTION,
    DEV_SPREAD_MIN, DEV_SPREAD_CAUTION,
    YIELD_ON_COST_MIN, LOAN_TO_COST_MAX, VACANCY_CAUTION,
    WEIGHTS, HIGH_RISK_CUTOFF, MEDIUM_RISK_CUTOFF,
)


def calculate_risk_score(row: pd.Series) -> tuple[int, str, str]:
    """
    Score a single property (one row of a DataFrame) against Ridgehouse's
    stated underwriting criteria.

    Returns (score, category, explanation).
    """
    score = 0
    reasons: list[str] = []

    if row["dscr"] < DSCR_MIN:
        score += WEIGHTS["dscr_fail"]
        reasons.append(
            f"DSCR ({row['dscr']:.2f}) below Ridgehouse's {DSCR_MIN:.2f}x stabilization threshold"
        )
    elif row["dscr"] < DSCR_CAUTION:
        score += WEIGHTS["dscr_caution"]
        reasons.append(f"DSCR ({row['dscr']:.2f}) close to minimum threshold")

    if row["development_spread"] < DEV_SPREAD_MIN:
        score += WEIGHTS["spread_fail"]
        reasons.append(
            f"Development spread ({row['development_spread']*100:.1f}%) too thin "
            "per Ridgehouse's build/pass criterion"
        )
    elif row["development_spread"] < DEV_SPREAD_CAUTION:
        score += WEIGHTS["spread_caution"]
        reasons.append(
            f"Development spread ({row['development_spread']*100:.1f}%) below comfortable margin"
        )

    if row["yield_on_cost"] < YIELD_ON_COST_MIN:
        score += WEIGHTS["yield_fail"]
        reasons.append(
            f"Yield on cost ({row['yield_on_cost']*100:.1f}%) below Ridgehouse's "
            f"~{YIELD_ON_COST_MIN*100:.0f}% threshold"
        )

    if row["loan_to_cost"] > LOAN_TO_COST_MAX:
        score += WEIGHTS["ltc_fail"]
        reasons.append(
            f"Loan-to-cost ({row['loan_to_cost']*100:.0f}%) above Ridgehouse's "
            f"~{LOAN_TO_COST_MAX*100:.0f}% cap"
        )

    if row["vacancy_rate"] > VACANCY_CAUTION:
        score += WEIGHTS["vacancy_fail"]
        reasons.append(f"Elevated vacancy/lease-up risk ({row['vacancy_rate']*100:.1f}%)")

    score = min(score, 100)

    if score >= HIGH_RISK_CUTOFF:
        category = "High Risk"
    elif score >= MEDIUM_RISK_CUTOFF:
        category = "Medium Risk"
    else:
        category = "Low Risk"

    explanation = (
        "; ".join(reasons)
        if reasons
        else "No significant risk factors identified against Ridgehouse's stated criteria"
    )

    return score, category, explanation


def apply_risk_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """Apply calculate_risk_score to every row of a metrics-enriched DataFrame."""
    df = df.copy()
    results = df.apply(calculate_risk_score, axis=1)
    df["risk_score"] = results.apply(lambda x: x[0])
    df["risk_category"] = results.apply(lambda x: x[1])
    df["risk_explanation"] = results.apply(lambda x: x[2])
    return df


if __name__ == "__main__":
    import sys
    sys.path.append("src")
    from metrics import calculate_metrics

    df = pd.read_csv("data/sample_properties.csv")
    df = calculate_metrics(df)
    df = apply_risk_scoring(df)
    print(df[["property_id", "risk_score", "risk_category", "risk_explanation"]].to_string())
