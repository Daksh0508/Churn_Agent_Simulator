"""
Tool layer: wraps the trained model, SHAP explainer, and customer data
as plain Python functions. These are the functions exposed to the LLM
agent as "tools" (function calling). Keeping them as pure functions with
clear docstrings makes it trivial to generate the tool schema and easy
to unit test independently of any LLM.
"""

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

# --- Load all artifacts once at import time ---
with open(MODELS_DIR / "xgb_model.pkl", "rb") as f:
    _xgb_model = pickle.load(f)

with open(MODELS_DIR / "explainer.pkl", "rb") as f:
    _explainer = pickle.load(f)

with open(MODELS_DIR / "feature_names.json") as f:
    _feature_names = json.load(f)

with open(MODELS_DIR / "test_customer_ids.json") as f:
    _test_customer_ids = json.load(f)

with open(MODELS_DIR / "eval_results.json") as f:
    _eval_results = json.load(f)

_X_test = np.load(MODELS_DIR / "X_test.npy")
_shap_values_test = np.load(MODELS_DIR / "shap_values_test.npy")
_xgb_probs_test = np.load(MODELS_DIR / "xgb_probs_test.npy")
_test_raw = pd.read_csv(MODELS_DIR / "test_raw.csv")
_test_raw_indexed = _test_raw.set_index("customerID")

_BEST_THRESHOLD = _eval_results["xgboost"]["best_threshold"]

_RAW_DISPLAY_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "NumAddOnServices", "IsNewCustomer",
    "PriceIncreaseRatio",
]


def _row_index_for_customer(customer_id: str) -> int:
    if customer_id not in _test_customer_ids:
        raise ValueError(
            f"Customer {customer_id} not found in the held-out test set. "
            f"This demo only serves predictions for the {len(_test_customer_ids)} "
            f"customers in the test split."
        )
    return _test_customer_ids.index(customer_id)


def list_at_risk_customers(top_n: int = 10, min_probability: Optional[float] = None) -> dict:
    """
    Returns the customers in the test set with the highest predicted churn
    probability, sorted descending. Use this to answer "who is about to churn".

    Args:
        top_n: how many customers to return (default 10).
        min_probability: optional floor; only return customers at or above
            this churn probability (0-1). If omitted, just returns top_n
            regardless of score.
    """
    order = np.argsort(-_xgb_probs_test)
    results = []
    for idx in order:
        prob = float(_xgb_probs_test[idx])
        if min_probability is not None and prob < min_probability:
            break
        cust_id = _test_customer_ids[idx]
        row = _test_raw_indexed.loc[cust_id]
        results.append({
            "customer_id": cust_id,
            "churn_probability": round(prob, 4),
            "predicted_label": "Churn" if prob >= _BEST_THRESHOLD else "Stay",
            "actual_label": row["Churn"],
            "tenure_months": int(row["tenure"]),
            "monthly_charges": float(row["MonthlyCharges"]),
            "contract": row["Contract"],
        })
        if len(results) >= top_n:
            break
    return {"customers": results, "decision_threshold": _BEST_THRESHOLD}


def get_customer_profile(customer_id: str) -> dict:
    """
    Returns the full raw profile (demographics, services, billing) for one
    customer, plus the model's churn prediction. Use this when the agent
    needs full context on a specific customer before explaining or
    recommending anything.
    """
    idx = _row_index_for_customer(customer_id)
    row = _test_raw_indexed.loc[customer_id]
    prob = float(_xgb_probs_test[idx])
    profile = {col: (row[col].item() if hasattr(row[col], "item") else row[col])
               for col in _RAW_DISPLAY_COLS}
    return {
        "customer_id": customer_id,
        "profile": profile,
        "churn_probability": round(prob, 4),
        "predicted_label": "Churn" if prob >= _BEST_THRESHOLD else "Stay",
        "actual_label": row["Churn"],
    }


def explain_prediction(customer_id: str, top_k: int = 6) -> dict:
    """
    Returns the top SHAP feature contributions for a customer's churn
    prediction — i.e. which factors pushed the prediction toward "Churn"
    (positive contribution) or "Stay" (negative contribution), ranked by
    magnitude. Use this to answer "why" a customer is predicted to churn.

    Args:
        customer_id: the customer to explain.
        top_k: how many top contributing features to return (default 6).
    """
    idx = _row_index_for_customer(customer_id)
    shap_row = _shap_values_test[idx]
    feature_vals = _X_test[idx]

    contributions = []
    for fname, sval, fval in zip(_feature_names, shap_row, feature_vals):
        contributions.append({
            "feature": fname,
            "shap_contribution": float(sval),
            "feature_value": float(fval),
            "direction": "increases_churn_risk" if sval > 0 else "decreases_churn_risk",
        })

    contributions.sort(key=lambda c: abs(c["shap_contribution"]), reverse=True)

    return {
        "customer_id": customer_id,
        "base_rate": float(_explainer.expected_value),
        "top_factors": contributions[:top_k],
    }


def what_if(customer_id: str, changes: dict) -> dict:
    """
    Simulates how the churn probability would change if specific attributes
    of a customer were different — e.g. changing their contract type or
    removing a price increase. Use this to test retention interventions
    before recommending them.

    Args:
        customer_id: the customer to simulate changes for.
        changes: dict mapping a raw column name to a new value, e.g.
            {"Contract": "Two year"} or {"TechSupport": "Yes"}.
            Valid columns: Contract, InternetService, OnlineSecurity,
            OnlineBackup, DeviceProtection, TechSupport, StreamingTV,
            StreamingMovies, PaperlessBilling, PaymentMethod, MultipleLines,
            PhoneService, MonthlyCharges, tenure.
    """
    idx = _row_index_for_customer(customer_id)
    original_row = _test_raw_indexed.loc[customer_id].copy()
    modified_row = original_row.copy()

    invalid_cols = [c for c in changes if c not in original_row.index]
    if invalid_cols:
        raise ValueError(f"Unknown columns for what_if simulation: {invalid_cols}")

    for col, val in changes.items():
        modified_row[col] = val

    # Re-run feature engineering + encoding for the single modified row
    # by reconstructing a one-row dataframe through the same pipeline
    # used at training time.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocess import engineer_features, build_model_matrix

    df_orig = pd.DataFrame([original_row])
    df_orig["customerID"] = customer_id
    df_orig["Churn"] = original_row["Churn"]

    df_mod = pd.DataFrame([modified_row])
    df_mod["customerID"] = customer_id
    df_mod["Churn"] = original_row["Churn"]

    # We need to build against the FULL feature schema, since a single
    # row's one-hot encoding will be missing columns that aren't present
    # in that row's categories. We do this by aligning to the saved
    # feature_names after encoding.
    def encode_single_row(df_row):
        df_eng = engineer_features(df_row)
        df_eng = df_eng.copy()
        for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]:
            df_eng[col] = df_eng[col].map({"Yes": 1, "No": 0})
        df_eng = df_eng.drop(columns=["Churn", "customerID"])
        multi_cat = ["gender", "MultipleLines", "InternetService", "OnlineSecurity",
                     "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                     "StreamingMovies", "Contract", "PaymentMethod"]
        df_eng = pd.get_dummies(df_eng, columns=multi_cat, drop_first=False)
        aligned = pd.DataFrame(columns=_feature_names)
        aligned = pd.concat([aligned, df_eng]).fillna(0)
        aligned = aligned[_feature_names]
        for c in aligned.columns:
            aligned[c] = pd.to_numeric(aligned[c], errors="coerce").fillna(0)
        return aligned.values.astype(float)

    X_orig = encode_single_row(df_orig)
    X_mod = encode_single_row(df_mod)

    prob_before = float(_xgb_model.predict_proba(X_orig)[0, 1])
    prob_after = float(_xgb_model.predict_proba(X_mod)[0, 1])

    return {
        "customer_id": customer_id,
        "changes_applied": changes,
        "churn_probability_before": round(prob_before, 4),
        "churn_probability_after": round(prob_after, 4),
        "absolute_change": round(prob_after - prob_before, 4),
        "predicted_label_before": "Churn" if prob_before >= _BEST_THRESHOLD else "Stay",
        "predicted_label_after": "Churn" if prob_after >= _BEST_THRESHOLD else "Stay",
    }


def get_model_performance_summary() -> dict:
    """
    Returns overall model evaluation metrics (ROC-AUC, precision, recall,
    F1, confusion matrix) on the held-out test set. Use this when asked
    about how reliable or accurate the model is.
    """
    xgb_res = _eval_results["xgboost"]
    return {
        "model": "XGBoost Classifier",
        "roc_auc": xgb_res["roc_auc"],
        "decision_threshold": xgb_res["best_threshold"],
        "precision_churners": xgb_res["report"]["1"]["precision"],
        "recall_churners": xgb_res["report"]["1"]["recall"],
        "f1_churners": xgb_res["report"]["1"]["f1-score"],
        "confusion_matrix": {
            "true_negative": xgb_res["confusion_matrix"][0][0],
            "false_positive": xgb_res["confusion_matrix"][0][1],
            "false_negative": xgb_res["confusion_matrix"][1][0],
            "true_positive": xgb_res["confusion_matrix"][1][1],
        },
        "note": "Compared against a logistic regression baseline with ROC-AUC "
                f"{_eval_results['logistic_regression']['roc_auc']:.4f} — XGBoost's "
                "edge is modest on this dataset, which is small and mostly categorical.",
    }


def get_global_feature_importance(top_k: int = 10) -> dict:
    """
    Returns the features with the largest average impact on churn
    predictions across the whole test set (mean absolute SHAP value).
    Use this to answer general questions like "what drives churn overall"
    rather than questions about one specific customer.
    """
    mean_abs_shap = np.abs(_shap_values_test).mean(axis=0)
    order = np.argsort(-mean_abs_shap)
    top_features = [
        {"feature": _feature_names[i], "mean_abs_shap_impact": float(mean_abs_shap[i])}
        for i in order[:top_k]
    ]
    return {"top_features": top_features}


# --- Tool schema for LLM function calling (Anthropic Messages API format) ---
TOOL_SCHEMAS = [
    {
        "name": "list_at_risk_customers",
        "description": list_at_risk_customers.__doc__,
        "input_schema": {
            "type": "object",
            "properties": {
                "top_n": {"type": "integer", "description": "How many customers to return"},
                "min_probability": {"type": "number", "description": "Minimum churn probability filter (0-1)"},
            },
        },
    },
    {
        "name": "get_customer_profile",
        "description": get_customer_profile.__doc__,
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "explain_prediction",
        "description": explain_prediction.__doc__,
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["customer_id"],
        },
    },
    {
        "name": "what_if",
        "description": what_if.__doc__,
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "changes": {
                    "type": "object",
                    "description": "Map of column name to new value, e.g. {'Contract': 'Two year'}",
                },
            },
            "required": ["customer_id", "changes"],
        },
    },
    {
        "name": "get_model_performance_summary",
        "description": get_model_performance_summary.__doc__,
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_global_feature_importance",
        "description": get_global_feature_importance.__doc__,
        "input_schema": {
            "type": "object",
            "properties": {"top_k": {"type": "integer"}},
        },
    },
]

TOOL_FUNCTIONS = {
    "list_at_risk_customers": list_at_risk_customers,
    "get_customer_profile": get_customer_profile,
    "explain_prediction": explain_prediction,
    "what_if": what_if,
    "get_model_performance_summary": get_model_performance_summary,
    "get_global_feature_importance": get_global_feature_importance,
}


if __name__ == "__main__":
    print(json.dumps(list_at_risk_customers(top_n=3), indent=2))
    print()
    top_cust = list_at_risk_customers(top_n=1)["customers"][0]["customer_id"]
    print(json.dumps(explain_prediction(top_cust), indent=2))
    print()
    print(json.dumps(what_if(top_cust, {"Contract": "Two year"}), indent=2))
