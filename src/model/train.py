"""
Trains and evaluates churn models.

Design notes:
- We train two models: a Logistic Regression baseline (interpretable,
  fast, sets a floor) and an XGBoost classifier (the model we'll actually
  ship). Reporting both is standard ML practice and shows the XGBoost
  gain isn't an artifact of comparing to nothing.
- We use a stratified train/test split (80/20) since churn is imbalanced
  (~26.5% positive class). Accuracy alone would be misleading here, so we
  report precision, recall, F1, and ROC-AUC.
- class_weight / scale_pos_weight is used to address imbalance, since in
  a real retention use case, missing a churner (false negative) is more
  costly than a false alarm (false positive) — a wasted retention offer
  costs little, a lost customer costs a lot.
- SHAP values are computed once on the held-out test set and cached to
  disk, since recomputing them per agent query would be slow.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    confusion_matrix, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocess import get_processed_dataset

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def train_and_evaluate():
    df_raw, X, y, feature_names, customer_ids = get_processed_dataset()

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, customer_ids, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # --- Baseline: Logistic Regression ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    lr_probs = log_reg.predict_proba(X_test_scaled)[:, 1]
    lr_preds = log_reg.predict(X_test_scaled)

    results["logistic_regression"] = {
        "roc_auc": float(roc_auc_score(y_test, lr_probs)),
        "f1": float(f1_score(y_test, lr_preds)),
        "report": classification_report(y_test, lr_preds, output_dict=True),
    }

    # --- Main model: XGBoost ---
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    xgb_preds = xgb_model.predict(X_test)

    results["xgboost"] = {
        "roc_auc": float(roc_auc_score(y_test, xgb_probs)),
        "f1": float(f1_score(y_test, xgb_preds)),
        "report": classification_report(y_test, xgb_preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, xgb_preds).tolist(),
    }

    # Pick the best threshold by maximizing F1 on precision-recall curve
    # (default 0.5 threshold is rarely optimal under class imbalance).
    precisions, recalls, thresholds = precision_recall_curve(y_test, xgb_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = float(thresholds[best_idx])
    results["xgboost"]["best_threshold"] = best_threshold
    results["xgboost"]["best_threshold_f1"] = float(f1_scores[best_idx])

    print("=== Logistic Regression (baseline) ===")
    print(f"ROC-AUC: {results['logistic_regression']['roc_auc']:.4f}")
    print(f"F1: {results['logistic_regression']['f1']:.4f}")
    print()
    print("=== XGBoost ===")
    print(f"ROC-AUC: {results['xgboost']['roc_auc']:.4f}")
    print(f"F1 (default threshold 0.5): {results['xgboost']['f1']:.4f}")
    print(f"Best threshold: {best_threshold:.3f} -> F1: {results['xgboost']['best_threshold_f1']:.4f}")
    print()
    print(classification_report(y_test, xgb_preds))

    # --- SHAP explainer, computed once on test set and cached ---
    print("Computing SHAP values on test set...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    # --- Persist everything the agent will need at inference time ---
    with open(MODELS_DIR / "xgb_model.pkl", "wb") as f:
        pickle.dump(xgb_model, f)

    with open(MODELS_DIR / "logreg_model.pkl", "wb") as f:
        pickle.dump({"model": log_reg, "scaler": scaler}, f)

    with open(MODELS_DIR / "explainer.pkl", "wb") as f:
        pickle.dump(explainer, f)

    np.save(MODELS_DIR / "shap_values_test.npy", shap_values)
    np.save(MODELS_DIR / "X_test.npy", X_test)
    np.save(MODELS_DIR / "y_test.npy", y_test)
    np.save(MODELS_DIR / "xgb_probs_test.npy", xgb_probs)

    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)

    with open(MODELS_DIR / "test_customer_ids.json", "w") as f:
        json.dump(ids_test.tolist(), f)

    with open(MODELS_DIR / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save the raw (human-readable) test rows so the agent can show
    # real customer attributes, not just the encoded matrix.
    df_raw_indexed = df_raw.set_index("customerID")
    test_raw = df_raw_indexed.loc[ids_test].reset_index()
    test_raw.to_csv(MODELS_DIR / "test_raw.csv", index=False)

    print(f"\nSaved model artifacts to {MODELS_DIR}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
