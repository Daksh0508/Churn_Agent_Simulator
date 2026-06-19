"""
Minimal Flask backend exposing:
  GET  /api/at-risk          -> ranked list of at-risk customers for the roster panel
  GET  /api/customer/<id>     -> full profile for one customer
  POST /api/chat              -> runs one turn of the agent loop, returns the
                                  answer + the tool-call trace (for the UI's
                                  "show reasoning" panel)
  GET  /api/model-summary     -> model eval metrics for the header stats

Keeping this thin on purpose: all real logic lives in src/model/tools.py and
src/agent/agent.py so it's testable without spinning up a server.
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "agent"))

import tools as T
from agent import run_agent

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

# In-memory conversation store keyed by a simple session id the frontend
# generates. Fine for a demo; would move to a real store for production.
_conversations = {}


@app.route("/api/at-risk")
def at_risk():
    top_n = int(request.args.get("top_n", 25))
    return jsonify(T.list_at_risk_customers(top_n=top_n))


@app.route("/api/customer/<customer_id>")
def customer(customer_id):
    try:
        return jsonify(T.get_customer_profile(customer_id))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/model-summary")
def model_summary():
    return jsonify(T.get_model_performance_summary())


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(force=True)
    message = payload.get("message", "")
    session_id = payload.get("session_id", "default")

    if not message.strip():
        return jsonify({"error": "message is required"}), 400

    history = _conversations.get(session_id, [])

    try:
        result = run_agent(message, conversation_history=history)
    except Exception as e:
        return jsonify({"error": f"Agent error: {e}"}), 500

    _conversations[session_id] = result["updated_history"]

    return jsonify({
        "final_text": result["final_text"],
        "steps": result["steps"],
    })


@app.route("/api/chat/reset", methods=["POST"])
def reset_chat():
    payload = request.get_json(force=True) or {}
    session_id = payload.get("session_id", "default")
    _conversations.pop(session_id, None)
    return jsonify({"ok": True})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=False)
