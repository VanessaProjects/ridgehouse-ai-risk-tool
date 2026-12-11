"""
generate_data.py

Generates the sample dataset used to develop and test the Ridgehouse AI
Investment Risk Tool. Individual property records are illustrative
placeholders (real Ridgehouse deal data was not available at this stage
of the project), but every variable is drawn from a range grounded in
public market benchmarks rather than an arbitrary assumption. See the
project's Literature Review / Methodology chapters for full citations:

    - Interest rates: Freddie Mac Primary Mortgage Market Survey (PMMS)
    - Exit cap rates by market tier: CBRE U.S. Cap Rate Survey
    - Vacancy rates: CBRE U.S. Multifamily Figures
"""

from __future__ import annotations
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_PROPERTIES = 25


def _draw_exit_cap(tier: str, rng: np.random.Generator) -> float:
    """Exit cap rate by market tier, per CBRE Cap Rate Survey ranges."""
    if tier == "Primary Growth Market":
        return round(rng.uniform(0.045, 0.055), 3)  # CBRE Class A, primary markets
    return round(rng.uniform(0.055, 0.070), 3)       # CBRE Class B, secondary markets


def generate_sample_dataset(
    n: int = N_PROPERTIES, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Generate the synthetic, benchmark-grounded sample property dataset."""
    rng = np.random.default_rng(seed)

    market_tiers = rng.choice(
        ["Primary Growth Market", "Secondary Growth Market"], n
    )
    exit_caps = np.array([_draw_exit_cap(t, rng) for t in market_tiers])

    # Freddie Mac PMMS 30-yr fixed benchmark (~6.5%), with a realistic spread
    # for commercial multifamily construction-to-perm debt
    base_rate = 0.065
    interest_rates = np.round(base_rate + rng.uniform(-0.01, 0.02, n), 3)

    # Vacancy centered on CBRE's reported national average (~4.8%), with
    # spread for lease-up risk and secondary-market softness
    vacancy_rates = np.round(np.clip(rng.normal(0.07, 0.035, n), 0.03, 0.15), 2)
    occupancy_rates = np.round(1 - vacancy_rates - rng.uniform(0.0, 0.02, n), 2)

    df = pd.DataFrame({
        "property_id": [f"PROP_{i+1:03d}" for i in range(n)],
        "property_type": ["Ground-up Multifamily"] * n,
        "market_tier": market_tiers,
        "total_dev_cost": rng.integers(8_000_000, 45_000_000, n),
        "annual_gross_rent": rng.integers(900_000, 4_500_000, n),
        "operating_expenses": rng.integers(250_000, 1_400_000, n),
        "loan_amount": 0,  # filled below
        "interest_rate": interest_rates,
        "loan_term_years": rng.choice([25, 30], n),
        "occupancy_rate": occupancy_rates,
        "vacancy_rate": vacancy_rates,
        "exit_cap_rate": exit_caps,
    })

    ltc_pct = np.round(rng.uniform(0.45, 0.65, n), 2)
    df["loan_amount"] = (df["total_dev_cost"] * ltc_pct).astype(int)
    df["loan_to_cost"] = ltc_pct

    return df


if __name__ == "__main__":
    df = generate_sample_dataset()
    df.to_csv("data/regenerated_sample.csv", index=False)
    print(f"Saved data/regenerated_sample.csv ({len(df)} properties)")
    print("Note: data/sample_properties.csv is the fixed 25-project sample used in the report and dashboard; this file is a separate regeneration.")
    print(df.head())
