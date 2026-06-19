# Churn Desk — An ML Model You Can Interrogate

A churn prediction system for telecom customers, wrapped in an LLM agent
that can explain *why* a customer is at risk and test retention offers
before recommending them — instead of just spitting out a probability.

```
"Which customers are about to churn, and why?"
  -> ranks customers by predicted churn risk (XGBoost)
  -> explains the top risk factors per customer (SHAP)
  -> simulates retention interventions and reports the real predicted effect
  -> all grounded in tool calls, not hallucinated numbers
```

## Why this project

Most "LLM + data" portfolio projects are either (a) a chatbot over PDFs with
no real modeling underneath, or (b) a Jupyter notebook with a confusion
matrix and nothing else. This project tries to sit in between: a real,
evaluated ML model, with an agent layer on top whose only job is to make
that model's reasoning legible to a non-technical retention rep — and to
*test* its own recommendations rather than just suggesting them.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  telco_churn.csv │ ──> │  preprocess.py   │ ──> │   train.py          │
│  (IBM dataset)   │     │  feature eng +   │     │   XGBoost + LogReg  │
└─────────────────┘     │  encoding        │     │   baseline, SHAP     │
                         └──────────────────┘     └──────────┬──────────┘
                                                              │ saves
                                                              ▼
                                                    ┌──────────────────┐
                                                    │   models/        │
                                                    │  (pkl + npy +    │
                                                    │   json artifacts)│
                                                    └────────┬─────────┘
                                                              │ loaded by
                                                              ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   index.html      │ <─ │   server.py      │ <─ │   tools.py        │
│  (chat + roster    │     │   Flask API      │     │   6 functions:     │
│   UI, vanilla JS)   │ ──>│   /api/chat etc. │ ──>│   rank, profile,    │
└──────────────────┘     └────────┬─────────┘     │   explain, what-if, │
                                    │               │   model summary,    │
                                    ▼               │   global importance │
                          ┌──────────────────┐     └──────────────────┘
                          │   agent.py        │
                          │   Claude + tool   │
                          │   use loop         │
                          └──────────────────┘
```

**The deliberate design choice:** the agent layer (`agent.py`) contains zero
ML logic. It only orchestrates calls to plain Python functions in
`tools.py`. This means the tool layer is unit-testable without an LLM
(see `tests/test_tools_eval.py`), and the agent's job is purely to decide
*which* tool to call and *how to phrase* the result — which is what an LLM
is actually good at.

## What's real here (and what to be honest about in an interview)

- **Dataset**: the public IBM Telco Customer Churn dataset (7,043 customers,
  ~26.5% churn rate, no synthetic data).
- **Model**: XGBoost (ROC-AUC 0.844, recall on churners 0.79) compared
  against a logistic regression baseline (ROC-AUC 0.846). Be ready for an
  interviewer to ask "why is your fancy model not beating the simple one" —
  the honest answer is in `models/eval_results.json` and the note returned
  by `get_model_performance_summary()`: this dataset is small, mostly
  categorical, and close to linearly separable, so XGBoost's main advantage
  (capturing complex interactions) doesn't have much room to show up. That's
  a real, defensible finding, not a bug.
- **Decision threshold**: chosen by maximizing F1 on the precision-recall
  curve rather than using the default 0.5, since churn is imbalanced and
  missing a churner is costlier than a false alarm in a real retention
  context.
- **SHAP faithfulness**: `tests/test_tools_eval.py` includes a test that
  checks the SHAP contributions returned by `explain_prediction()` actually
  reconstruct the model's predicted probability (within tolerance) — this
  catches the failure mode where an explanation *looks* plausible but isn't
  actually faithful to the model producing it.
- **What-if simulation**: re-runs the full feature-engineering and encoding
  pipeline for a single modified row, so simulated changes are scored by
  the real trained model, not a heuristic guess.

## Project structure

```
churn-agent/
├── data/telco_churn.csv          # raw dataset
├── models/                        # trained model + SHAP artifacts (generated)
├── src/
│   ├── model/
│   │   ├── preprocess.py          # feature engineering + encoding
│   │   ├── train.py               # trains XGBoost + LogReg baseline, saves artifacts
│   │   └── tools.py               # the 6 agent-callable tool functions
│   └── agent/
│       └── agent.py               # Claude tool-use orchestration loop
├── app/
│   ├── server.py                  # Flask API
│   └── static/index.html          # frontend (vanilla JS, no build step)
├── tests/
│   ├── test_tools_eval.py         # deterministic eval harness (free, run in CI)
│   └── test_agent_llm.py          # LLM behavior eval (costs tokens, run manually)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt

# 1. Train the model (takes ~30s, writes everything to models/)
cd src/model
python3 train.py

# 2. Set your Google API key
export GOOGLE_API_KEY=your-google-key-here

# 3. Run the backend
cd ../../app
python3 server.py
# -> serves the UI at http://localhost:5050

# 4. (Optional) run the deterministic eval suite
cd ../..
pytest tests/test_tools_eval.py -v

# 5. (Optional) run the LLM behavior eval — costs API tokens
python3 tests/test_agent_llm.py
```

Open `http://localhost:5050` in a browser. Click any customer in the
left-hand roster to ask the agent about them directly, or type a free-form
question — try the suggestion chips first.

## The six agent tools

| Tool | Purpose |
|---|---|
| `list_at_risk_customers` | Rank customers by predicted churn probability |
| `get_customer_profile` | Full raw attributes + prediction for one customer |
| `explain_prediction` | Top SHAP factors driving one customer's prediction |
| `what_if` | Simulate an attribute change and report the real predicted effect |
| `get_model_performance_summary` | Eval metrics (ROC-AUC, precision/recall, confusion matrix) |
| `get_global_feature_importance` | Aggregate SHAP importance across all customers |

## Things to extend if you want to go further

- Swap the in-memory conversation store in `server.py` for SQLite/Redis.
- Add a second dataset (e.g. e-commerce) and a model-selector to show the
  pipeline generalizes, not just overfits one CSV.
- Add a cost-sensitivity layer: estimate retention-offer cost vs.
  customer lifetime value so the agent can recommend *whether* an offer is
  worth making, not just whether it reduces churn probability.
- Stream the agent's tool-call trace token-by-token instead of waiting for
  the full turn (the current implementation is request/response, not
  streaming).
