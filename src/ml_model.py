"""
ml_model.py

Predictive risk classification model for the Ridgehouse AI Investment Risk
Tool. A Random Forest classifier is trained to predict the rule-based risk
category (from risk_model.py) directly from the underlying financial
features, providing a second, model-based perspective alongside the
transparent rule-based score.

Feature importance is used as an explainability check: if the model
independently identifies the same variables Ridgehouse named as most
important (development spread, yield on cost, DSCR), that is face-valid
evidence the model has learned something consistent with real underwriting
judgment, not an arbitrary pattern.
"""

from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from config import ML_FEATURES


def train_risk_model(df: pd.DataFrame, random_state: int = 42):
    """
    Train a Random Forest classifier to predict risk_category from
    ML_FEATURES (see config.py). Returns (model, label_encoder).
    """
    X = df[ML_FEATURES]
    y = df["risk_category"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=100, random_state=random_state, max_depth=5
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on Test Set: {accuracy:.2%}")

    # Guard against a class being entirely absent from a small test split
    labels_present = sorted(set(y_test) | set(y_pred))
    names_present = label_encoder.inverse_transform(labels_present)
    print(
        classification_report(
            y_test, y_pred, labels=labels_present, target_names=names_present, zero_division=0
        )
    )

    return model, label_encoder


def get_feature_importance(model: RandomForestClassifier) -> pd.DataFrame:
    """Return feature importances as a DataFrame sorted highest to lowest."""
    return (
        pd.DataFrame({"feature": ML_FEATURES, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def predict_new_property(model, label_encoder, feature_row: dict) -> tuple[str, float]:
    """
    Predict risk category for a single new property.

    feature_row: dict with keys matching ML_FEATURES.
    Returns (predicted_category, confidence).
    """
    X_new = pd.DataFrame([feature_row])[ML_FEATURES]
    pred_encoded = model.predict(X_new)[0]
    pred_proba = model.predict_proba(X_new)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]
    confidence = max(pred_proba)
    return pred_label, confidence


if __name__ == "__main__":
    import sys
    sys.path.append("src")
    from metrics import calculate_metrics
    from risk_model import apply_risk_scoring

    df = pd.read_csv("data/sample_properties.csv")
    df = calculate_metrics(df)
    df = apply_risk_scoring(df)

    print("TRAINING RISK PREDICTION MODEL")
    model, label_encoder = train_risk_model(df)

    print("\nFEATURE IMPORTANCE")
    importance = get_feature_importance(model)
    print(importance.to_string(index=False))
