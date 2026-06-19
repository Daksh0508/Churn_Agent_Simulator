"""
End-to-end agent quality eval. Unlike test_tools_eval.py (free, deterministic,
runs in CI), this calls the real Claude API and costs tokens, so it's meant
to be run manually when you change the system prompt or tool schemas, not on
every commit.

This checks BEHAVIOR, not exact wording: did the agent call the tools we'd
expect a competent analyst to call for this question? This is the standard
"LLM-as-judge over tool traces" pattern used in real agent evals -- we don't
grade the prose, we grade the trace.

Usage:
    export GOOGLE_API_KEY=your-google-key-here
    python3 tests/test_agent_llm.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "agent"))
from agent import run_agent

EVAL_CASES = [
    {
        "question": "Which customers are most likely to churn right now?",
        "expected_tools": {"list_at_risk_customers"},
        "description": "Broad 'who's at risk' question should trigger the ranking tool, not a specific-customer tool.",
    },
    {
        "question": "Why is customer churn happening for our highest-risk customer?",
        "expected_tools": {"list_at_risk_customers", "explain_prediction"},
        "description": "A 'why' question about a specific (even if unnamed) customer should chain ranking -> explanation.",
    },
    {
        "question": "What's driving churn across our whole customer base in general?",
        "expected_tools": {"get_global_feature_importance"},
        "description": "General/aggregate question should use the global importance tool, not a per-customer one.",
    },
    {
        "question": "How accurate is this churn model? Can we trust it?",
        "expected_tools": {"get_model_performance_summary"},
        "description": "Question about model reliability should pull real eval metrics, not be answered from the model's general training knowledge.",
    },
    {
        "question": "Find our highest-risk customer and suggest a retention offer for them, "
                     "and tell me if it would actually work.",
        "expected_tools": {"list_at_risk_customers", "explain_prediction", "what_if"},
        "description": "Full recommendation flow should chain rank -> explain -> simulate, per the system prompt's stated process.",
    },
]


def run_eval():
    total = len(EVAL_CASES)
    passed = 0

    for i, case in enumerate(EVAL_CASES, 1):
        print(f"\n[{i}/{total}] {case['question']}")
        result = run_agent(case["question"])
        tools_called = {s["tool"] for s in result["steps"]}

        missing = case["expected_tools"] - tools_called
        ok = len(missing) == 0

        status = "PASS" if ok else "FAIL"
        print(f"  expected (subset): {case['expected_tools']}")
        print(f"  actually called:   {tools_called}")
        print(f"  -> {status}" + (f" (missing: {missing})" if missing else ""))

        if ok:
            passed += 1

    print(f"\n{passed}/{total} cases called the expected tool(s).")
    print("Note: this checks tool-use behavior, not answer quality -- "
          "read the final_text manually for a qualitative read.")


if __name__ == "__main__":
    run_eval()
