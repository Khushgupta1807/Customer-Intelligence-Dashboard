"""
model.py — Churn-prediction model using RandomForestClassifier.

Features : delivery_days, price, freight_value, product_category_enc
Target   : is_1star (binary — 1 = customer left a 1-star review)

The trained model and label encoder are cached to disk via joblib so
subsequent runs skip retraining.
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "churn_model.joblib")
_ENCODER_PATH = os.path.join(os.path.dirname(__file__), "label_encoder.joblib")

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
FEATURE_COLS = ["delivery_days", "price", "freight_value", "product_category_enc"]
TARGET_COL = "is_1star"


def _encode_categories(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Label-encode product_category_name → product_category_enc."""
    le = LabelEncoder()
    df = df.copy()
    df["product_category_enc"] = le.fit_transform(
        df["product_category_name"].astype(str)
    )
    return df, le


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int = 12,
) -> dict:
    """
    Train a RandomForestClassifier and persist it with joblib.

    Returns
    -------
    dict with keys:
        model, encoder, accuracy, report, feature_importances, X_test, y_test
    """
    df_enc, le = _encode_categories(df)

    X = df_enc[FEATURE_COLS].values
    y = df_enc[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Feature importances as {name: importance}
    importances = dict(zip(FEATURE_COLS, clf.feature_importances_))

    # Persist
    joblib.dump(clf, _MODEL_PATH)
    joblib.dump(le, _ENCODER_PATH)

    return {
        "model": clf,
        "encoder": le,
        "accuracy": acc,
        "report": report,
        "feature_importances": importances,
        "X_test": X_test,
        "y_test": y_test,
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_model() -> tuple | None:
    """Load cached model and encoder from disk. Returns (model, encoder) or None."""
    if os.path.exists(_MODEL_PATH) and os.path.exists(_ENCODER_PATH):
        return joblib.load(_MODEL_PATH), joblib.load(_ENCODER_PATH)
    return None


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_churn(model, encoder, df: pd.DataFrame) -> pd.DataFrame:
    """
    Append churn_prediction and churn_probability columns to df.

    Parameters
    ----------
    model   : trained RandomForestClassifier
    encoder : fitted LabelEncoder for product_category_name
    df      : DataFrame with raw columns

    Returns
    -------
    pd.DataFrame  copy of df with new columns.
    """
    df = df.copy()
    df["product_category_enc"] = encoder.transform(
        df["product_category_name"].astype(str)
    )
    X = df[FEATURE_COLS].values
    df["churn_prediction"] = model.predict(X)
    df["churn_probability"] = model.predict_proba(X)[:, 1]
    return df
