# Multifamily Development Risk Assessment: Using Ridgehouse Companies' Underwriting Criteria

Final project, Master of Arts in Human-Centered Artificial Intelligence, Lindenwood University (CAH 61000), by Vanesa Hodzic.

A rule-based screening tool for ground-up multifamily development. It calculates seven underwriting metrics, scores five risk checks, returns a Low, Medium, or High rating with a plain-language explanation, and runs a Random Forest only as a consistency check on the rules. The rating always comes from the rules.

**Not an endorsed tool.** Ridgehouse Companies has not reviewed, tested, or endorsed this tool. The 25 projects are synthetic. The 1.5% spread minimum, the 10% vacancy flag, the caution bands, the point weights, and the score cutoffs are the author's assumptions. Ridgehouse's Investment Approach Q&A gives approximate figures for DSCR (about 1.20), yield on cost (about 7%), and loan-to-cost (about 60%) and names the development spread as the build-or-pass metric without a number.

## Results (25 synthetic projects)

- Rule-based ratings: 12 Low, 1 Medium, 12 High.
- Random Forest (100 trees, depth 5, 17 train / 8 test, seed 42): agrees with the rules on 8 of 8 held-out projects. This is agreement with the rules, not predictive accuracy. The test set has no Medium project.
- Net operating income = annual gross rent x (1 - vacancy rate) - operating expenses.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Open `docs/index.html` in a browser for the interactive dashboard (no server needed). The live calculator uses the same scoring logic as `src/risk_model.py`.

## Structure

- `src/config.py` all thresholds, weights, and cutoffs, with the source of each
- `src/metrics.py` metric calculations
- `src/risk_model.py` rule-based scoring and explanations
- `src/ml_model.py` Random Forest consistency check
- `generate_data.py` generates a new synthetic sample (the report uses `data/sample_properties.csv`)
- `data/` the 25 projects and their scored results
- `docs/index.html` the dashboard
- `figures/` report figures
