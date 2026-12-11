"""Reproduces the report's results from data/sample_properties.csv."""
import sys
sys.path.append("src")
import pandas as pd
import config
from metrics import calculate_metrics
from risk_model import apply_risk_scoring
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = apply_risk_scoring(calculate_metrics(pd.read_csv("data/sample_properties.csv")))
print(df["risk_category"].value_counts().to_string())
X, y = df[config.ML_FEATURES], df["risk_category"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5).fit(Xtr, ytr)
pred = model.predict(Xte)
print(f"Agreement with rules on {len(yte)} held-out projects: {(pred == yte.values).sum()}/{len(yte)}")
print(pd.Series(model.feature_importances_, index=config.ML_FEATURES).sort_values(ascending=False).round(3).to_string())
df.to_csv("data/scored_projects.csv", index=False)
