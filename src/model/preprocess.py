"""
Data preprocessing for the Telco Customer Churn dataset.

Design notes:
- TotalCharges arrives as a string with some blank values (new customers
  with 0 tenure). We coerce to numeric and impute with 0, since a customer
  with 0 months tenure has logically paid $0 total.
- We keep a human-readable copy of the dataframe (df_raw) separate from the
  model-ready encoded matrix (X), because the agent needs to show humans
  the raw categorical values ("Contract: Month-to-month") not one-hot codes.
- Binary categoricals are mapped to 0/1. Multi-class categoricals are
  one-hot encoded. SeniorCitizen is already 0/1 in the source data.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "telco_churn.csv"

BINARY_MAP = {"Yes": 1, "No": 0}

BINARY_COLS = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"
]

MULTI_CAT_COLS = [
    "gender", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaymentMethod"
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a few derived features that tend to carry real signal for churn."""
    df = df.copy()
    # Average monthly spend over the customer's lifetime vs current monthly
    # charge — a customer paying much more now than their historical average
    # may be price-shocked and a churn risk.
    df["AvgHistoricalMonthly"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["PriceIncreaseRatio"] = df["MonthlyCharges"] / df["AvgHistoricalMonthly"].replace(0, np.nan)
    df["PriceIncreaseRatio"] = df["PriceIncreaseRatio"].fillna(1.0)

    # Count of subscribed "add-on" services — more add-ons can mean more
    # lock-in (harder to churn) or more monthly cost (easier to churn).
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
    df["NumAddOnServices"] = (df[addon_cols] == "Yes").sum(axis=1)

    # New-customer flag — tenure <= 3 months is a classic churn risk window.
    df["IsNewCustomer"] = (df["tenure"] <= 3).astype(int)

    return df


def build_model_matrix(df: pd.DataFrame):
    """
    Returns (X, y, feature_names, customer_ids) ready for model training.
    Keeps encoding simple and transparent (no scaling needed for tree models).
    """
    df = df.copy()
    customer_ids = df["customerID"].values

    for col in BINARY_COLS:
        df[col] = df[col].map(BINARY_MAP)

    y = df["Churn"]
    df = df.drop(columns=["Churn", "customerID"])

    df = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=False)

    # Coerce any remaining object columns defensively.
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    feature_names = df.columns.tolist()
    X = df.values.astype(float)
    return X, y.values, feature_names, customer_ids


def get_processed_dataset():
    """One-call convenience function used by training and the agent."""
    df_raw = load_raw()
    df_raw = engineer_features(df_raw)
    X, y, feature_names, customer_ids = build_model_matrix(df_raw)
    return df_raw, X, y, feature_names, customer_ids


if __name__ == "__main__":
    df_raw, X, y, feature_names, customer_ids = get_processed_dataset()
    print(f"Raw shape: {df_raw.shape}")
    print(f"Model matrix shape: {X.shape}")
    print(f"Churn rate: {y.mean():.3f}")
    print(f"Feature count: {len(feature_names)}")
