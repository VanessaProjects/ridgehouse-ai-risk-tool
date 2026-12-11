"""
metrics.py

Financial metric calculations for the Ridgehouse AI Investment Risk Tool.

Metrics are framed for a ground-up developer's underwriting approach
(yield on cost, development spread, loan-to-cost) rather than a
stabilized-asset acquisition model (cap rate, purchase price). This
reflects Ridgehouse Companies' own description of their process: "we
don't buy to a cap rate -- we build to a yield on cost."
"""

from __future__ import annotations
import pandas as pd


def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all underwriting metrics for a DataFrame of development deals.

    Expected input columns:
        total_dev_cost, annual_gross_rent, operating_expenses, loan_amount,
        interest_rate, loan_term_years, exit_cap_rate, loan_to_cost

    Adds the following calculated columns:
        net_operating_income, yield_on_cost, development_spread,
        monthly_debt_service, annual_debt_service, dscr, equity_invested,
        annual_cash_flow, cash_on_cash_return, gross_rent_multiplier

    Returns a copy of the input DataFrame; does not mutate the original.
    """
    df = df.copy()

    # Net Operating Income
    df["effective_gross_income"] = df["annual_gross_rent"] * (1 - df["vacancy_rate"])
    df["net_operating_income"] = df["effective_gross_income"] - df["operating_expenses"]

    # Yield on Cost -- Ridgehouse's primary "build vs. buy" metric
    df["yield_on_cost"] = df["net_operating_income"] / df["total_dev_cost"]

    # Development Spread = Yield on Cost - Exit Cap Rate.
    # Per Ridgehouse: "that spread is what tells us to build or pass."
    df["development_spread"] = df["yield_on_cost"] - df["exit_cap_rate"]

    # Standard amortizing loan payment formula for debt service
    monthly_rate = df["interest_rate"] / 12
    n_payments = df["loan_term_years"] * 12
    df["monthly_debt_service"] = (
        df["loan_amount"] * monthly_rate * (1 + monthly_rate) ** n_payments
    ) / ((1 + monthly_rate) ** n_payments - 1)
    df["annual_debt_service"] = df["monthly_debt_service"] * 12

    # Debt Service Coverage Ratio
    df["dscr"] = df["net_operating_income"] / df["annual_debt_service"]

    # Cash-on-cash return (secondary metric -- Ridgehouse noted this is
    # "less central for ground-up development" than long-term stabilized returns)
    df["equity_invested"] = df["total_dev_cost"] - df["loan_amount"]
    df["annual_cash_flow"] = df["net_operating_income"] - df["annual_debt_service"]
    df["cash_on_cash_return"] = df["annual_cash_flow"] / df["equity_invested"]

    # Gross Rent Multiplier (secondary sanity-check metric)
    df["gross_rent_multiplier"] = df["total_dev_cost"] / df["annual_gross_rent"]

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/sample_properties.csv")
    result = calculate_metrics(df)
    print(
        result[
            ["property_id", "yield_on_cost", "development_spread", "dscr", "loan_to_cost"]
        ].round(4)
    )
