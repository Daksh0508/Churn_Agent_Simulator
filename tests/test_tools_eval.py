"""
Eval harness for the agent's TOOL LAYER (not the LLM call itself).

Why this matters: the most common failure mode in "LLM + tools" projects
isn't the LLM being dumb, it's the tools returning wrong or inconsistent
results that the LLM then confidently reports. This harness checks the
*deterministic* contracts the agent depends on — things that must be true
regardless of which LLM is driving the tool calls:

  1. Predictions are consistent with the model's own training (no off-by-one
     indexing bugs between customer_id <-> feature row <-> SHAP row).
  2. explain_prediction's SHAP contributions actually sum to (close to) the
     model's logit output, i.e. the explanation is faithful to the model,
     not just plausible-looking.
  3. what_if simulations move in the expected direction for known-good
     interventions (e.g. longer contracts should not increase predicted
     churn risk, on average).
  4. Tool error handling degrades gracefully on bad input.

A small separate LLM-quality eval (test_agent_llm.py) checks end-to-end
behavior using the real Claude API and is run manually since it costs
tokens; this file runs in CI / locally for free.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "model"))
import tools as T


def test_at_risk_list_is_sorted_descending():
    result = T.list_at_risk_customers(top_n=20)
    probs = [c["churn_probability"] for c in result["customers"]]
    assert probs == sorted(probs, reverse=True), "at-risk list must be sorted by probability descending"


def test_at_risk_min_probability_filter():
    result = T.list_at_risk_customers(top_n=50, min_probability=0.9)
    assert all(c["churn_probability"] >= 0.9 for c in result["customers"])


def test_customer_profile_matches_prediction_consistency():
    """The customer_id used for a profile lookup and for explain_prediction
    must resolve to the SAME underlying row -- this catches index drift bugs
    between test_customer_ids.json, X_test.npy, and shap_values_test.npy."""
    sample = T.list_at_risk_customers(top_n=5)["customers"]
    for c in sample:
        cid = c["customer_id"]
        profile = T.get_customer_profile(cid)
        assert profile["churn_probability"] == c["churn_probability"], (
            f"Mismatch for {cid}: list says {c['churn_probability']}, "
            f"profile says {profile['churn_probability']}"
        )


def test_shap_explanation_is_faithful_to_model_output():
    """SHAP values + base rate should approximately reconstruct the model's
    raw margin output for that row. This is the core 'is the explanation
    actually true' check -- a plausible-looking explanation that doesn't
    sum correctly would be a serious, hard-to-notice bug."""
    sample_customers = T.list_at_risk_customers(top_n=5)["customers"]
    for c in sample_customers:
        cid = c["customer_id"]
        explanation = T.explain_prediction(cid, top_k=100)  # get ALL features
        total_shap = sum(f["shap_contribution"] for f in explanation["top_factors"])
        reconstructed_margin = explanation["base_rate"] + total_shap
        reconstructed_prob = 1 / (1 + np.exp(-reconstructed_margin))

        actual_prob = c["churn_probability"]
        assert abs(reconstructed_prob - actual_prob) < 0.01, (
            f"SHAP values for {cid} don't reconstruct the model's predicted "
            f"probability (got {reconstructed_prob:.4f}, expected {actual_prob:.4f}). "
            f"The explanation would be misleading."
        )


def test_what_if_longer_contract_does_not_increase_risk_on_average():
    """Sanity check on simulator direction: moving month-to-month customers
    to a two-year contract should, on average, REDUCE predicted churn risk.
    If this fails, the what_if encoding pipeline likely has a bug (e.g. the
    one-hot alignment silently zeroing out the wrong column)."""
    at_risk = T.list_at_risk_customers(top_n=15)["customers"]
    month_to_month = [c for c in at_risk if c["contract"] == "Month-to-month"]
    assert len(month_to_month) > 0, "expected some month-to-month customers in the at-risk list"

    deltas = []
    for c in month_to_month[:8]:
        result = T.what_if(c["customer_id"], {"Contract": "Two year"})
        deltas.append(result["absolute_change"])

    avg_delta = sum(deltas) / len(deltas)
    assert avg_delta < 0, (
        f"Expected switching to a two-year contract to reduce churn risk on "
        f"average, got average change of {avg_delta:+.4f}"
    )


def test_what_if_rejects_unknown_column():
    with pytest.raises(ValueError):
        T.what_if(T.list_at_risk_customers(top_n=1)["customers"][0]["customer_id"],
                  {"NotARealColumn": "x"})


def test_unknown_customer_id_raises_clear_error():
    with pytest.raises(ValueError):
        T.get_customer_profile("NOT-A-REAL-ID")


def test_global_feature_importance_is_nonnegative_and_sorted():
    result = T.get_global_feature_importance(top_k=10)
    impacts = [f["mean_abs_shap_impact"] for f in result["top_features"]]
    assert all(i >= 0 for i in impacts)
    assert impacts == sorted(impacts, reverse=True)


def test_model_performance_summary_is_internally_consistent():
    summary = T.get_model_performance_summary()
    cm = summary["confusion_matrix"]
    tp, fn = cm["true_positive"], cm["false_negative"]
    recall_from_cm = tp / (tp + fn)
    assert abs(recall_from_cm - summary["recall_churners"]) < 0.01, (
        "Reported recall doesn't match the confusion matrix -- "
        "these must come from the same evaluation run."
    )


def test_known_high_risk_profile_shape():
    """Directional sanity check using domain knowledge: a brand-new
    (tenure=1), month-to-month, no-tech-support customer should be
    predicted as relatively high risk. If this fails, something about
    the model or feature engineering likely regressed."""
    at_risk = T.list_at_risk_customers(top_n=10)["customers"]
    new_month_to_month = [
        c for c in at_risk
        if c["tenure_months"] <= 2 and c["contract"] == "Month-to-month"
    ]
    assert len(new_month_to_month) >= 3, (
        "Expected the model's top-10 at-risk list to be dominated by new, "
        "month-to-month customers, consistent with known churn patterns "
        "in this domain."
    )


if __name__ == "__main__":
    import subprocess
    subprocess.run(["pytest", __file__, "-v"])
