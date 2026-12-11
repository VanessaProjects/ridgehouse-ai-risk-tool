"""
config.py

Central configuration for the Ridgehouse AI Investment Risk Tool.

All underwriting thresholds below are sourced directly from Ridgehouse
Companies' "Investment Approach — Q&A" (June 3, 2026), prepared in response
to this thesis project's research questions. Keeping thresholds here, in one
place, means the risk logic in risk_model.py never hard-codes a business
rule -- it just reads this file. If Ridgehouse's criteria change, only this
file needs to change.
"""

# --- Risk thresholds (Ridgehouse Investment Approach Q&A, June 2026) ---

DSCR_MIN = 1.20                 # "Minimum debt service coverage ratio... around 1.20x
                                 #  for a development deal at stabilization."
DSCR_CAUTION = 1.35              # Soft caution band above the hard minimum.

DEV_SPREAD_MIN = 0.015           # AUTHOR'S ASSUMPTION. Ridgehouse says "that spread is what
                                 #  tells us to build or pass" but gives no number.
DEV_SPREAD_CAUTION = 0.02

YIELD_ON_COST_MIN = 0.07         # "Our threshold is roughly a 7% yield on cost."

LOAN_TO_COST_MAX = 0.60          # "Loan-to-cost... which we generally cap around 60%."

VACANCY_CAUTION = 0.10           # General multifamily underwriting benchmark used to
                                 # flag lease-up risk, supporting Ridgehouse's stated
                                 # concern about "lease-up pace" risk.

# --- Risk score weighting ---
# Points assigned per failed threshold. These weights are the author's own
# judgment. Ridgehouse's Q&A names development spread as the metric that matters
# most, and gives no weights. DSCR is weighted equally because it decides whether
# a project can service its loan. Loan-to-cost and vacancy are secondary.

WEIGHTS = {
    "dscr_fail": 35,
    "dscr_caution": 12,
    "spread_fail": 35,
    "spread_caution": 15,
    "yield_fail": 15,
    "ltc_fail": 10,
    "vacancy_fail": 10,
}

# --- Risk category cutoffs (0-100 composite score) ---
HIGH_RISK_CUTOFF = 45
MEDIUM_RISK_CUTOFF = 20

# --- ML model features ---
# Features used by the Random Forest classifier in ml_model.py. Kept here so
# the feature list is defined once and imported everywhere it's needed.
ML_FEATURES = [
    "yield_on_cost",
    "development_spread",
    "dscr",
    "loan_to_cost",
    "occupancy_rate",
    "vacancy_rate",
    "gross_rent_multiplier",
]
