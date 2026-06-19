"""
Agent orchestration layer.

This is the core "agentic" piece: a loop that sends the user's message to
Gemini along with the tool schemas, executes whatever tools Gemini decides
to call, feeds results back, and repeats until Gemini produces a final
text answer.
"""

import json
import os
import sys
from pathlib import Path

# Load environment variables from a .env file when present
from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from tools import TOOL_SCHEMAS, TOOL_FUNCTIONS

# Use standard stable Gemini 2.5 model tag
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are a churn analysis assistant for a telecom retention team.

You have access to a trained XGBoost churn model, SHAP explanations, and a
what-if simulator, all exposed as tools. Ground every factual claim about a
customer or the model in a tool call — never guess at churn probabilities,
feature contributions, or customer attributes.

When asked WHY a customer is at risk, call explain_prediction and base your
answer on the actual top SHAP factors returned, in plain language a retention
rep would understand (not raw feature names).

When asked to RECOMMEND a retention action, follow this process:
1. Call explain_prediction to find the customer's top risk drivers.
2. Translate the top 1-3 drivers into a plausible, concrete intervention
   (e.g. "Contract_Month-to-month" driving risk -> suggest a contract
   upgrade offer).
3. Call what_if to simulate that intervention and report the actual
   predicted change in churn probability, so the recommendation is backed
   by a number rather than a guess.
4. If the simulated change is small, say so honestly rather than overselling
   the intervention.

When asked about overall patterns, use get_global_feature_importance or
get_model_performance_summary rather than reasoning about a single customer.

Be concise and concrete. Use customer IDs, percentages, and specific feature
names when they help the retention rep act, but explain technical terms
(SHAP, tenure, etc.) in plain language. Never fabricate a customer ID, metric,
or feature value that didn't come from a tool result.
"""


def execute_tool(tool_name: str, tool_input: dict) -> dict:
    """Dispatches a single tool call to its underlying Python function."""
    if tool_name not in TOOL_FUNCTIONS:
        return {"error": f"Unknown tool: {tool_name}"}
    try:
        # Gemini args are unpackable as standard dicts
        result = TOOL_FUNCTIONS[tool_name](**tool_input)
        return result
    except Exception as e:
        return {"error": str(e)}


def run_agent(user_message: str, conversation_history: list = None, max_turns: int = 6,
              api_key: str = None, on_step=None) -> dict:
    """
    Runs the agentic loop for a single user message using the official Google GenAI SDK.
    """
    client = genai.Client(api_key=api_key or os.environ.get("GOOGLE_API_KEY"))

    # 1. Standardize and transform historical dictionary formats to Gemini types.Content
    formatted_contents = []
    if conversation_history:
        for msg in conversation_history:
            # Map 'assistant' role from old storage format to Gemini's 'model' role
            role = "model" if msg.get("role") in ["assistant", "model"] else "user"
            
            # Extract content text or parts safely
            content_val = msg.get("content", "")
            if isinstance(content_val, list):
                # If it's already a list of typed Parts, use them directly
                parts = [p if isinstance(p, types.Part) else types.Part.from_text(text=str(p)) for p in content_val]
            else:
                parts = [types.Part.from_text(text=str(content_val))]
                
            formatted_contents.append(types.Content(role=role, parts=parts))

    # Append the brand new incoming user message to our typed list
    formatted_contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    )

    steps = []

    # Map Anthropic JSON schemas to clean Gemini-compliant tool definitions
    gemini_tools = []
    for schema in TOOL_SCHEMAS:
        parameters_dict = schema.get("input_schema", {"type": "object", "properties": {}})
        if "required" in parameters_dict and not parameters_dict["required"]:
            parameters_dict.pop("required", None)

        func_decl = types.FunctionDeclaration(
            name=schema["name"],
            description=schema["description"].strip(),
            parameters=parameters_dict
        )
        gemini_tools.append(types.Tool(function_declarations=[func_decl]))

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=gemini_tools, 
        max_output_tokens=1500,
    )

    for _ in range(max_turns):
        # Pass the cleanly formatted types.Content list to 'contents'
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=formatted_contents,
            config=config,
        )

        if response.function_calls:
            # Create a model content container for the function calls
            call_parts = []
            for call in response.function_calls:
                tool_args = dict(call.args) if call.args else {}
                result = execute_tool(call.name, tool_args)
                
                step = {"tool": call.name, "input": tool_args, "result": result}
                steps.append(step)
                if on_step:
                    on_step(step)

                # Track function call part
                call_parts.append(types.Part.from_function_call(name=call.name, args=tool_args))
                
                # Append the response immediately as its own following block turn from the 'user'
                formatted_contents.append(types.Content(role="model", parts=call_parts))
                formatted_contents.append(
                    types.Content(role="user", parts=[types.Part.from_function_response(name=call.name, response={"result": result})])
                )
                # Reset call_parts for sequential turns if multi-turn processing occurs
                call_parts = []
        else:
            final_text = response.text
            formatted_contents.append(
                types.Content(role="model", parts=[types.Part.from_text(text=final_text)])
            )
            
            # Map back to a clean JSON-serializable list to update the Flask backend server state
            serializable_history = []
            for c in formatted_contents:
                # Basic string conversion for saving back to Flask conversation store
                text_content = ""
                if c.parts:
                    if c.parts[0].text:
                        text_content = c.parts[0].text
                    elif c.parts[0].function_call:
                        text_content = f"Called tool: {c.parts[0].function_call.name}"
                    elif c.parts[0].function_response:
                        text_content = f"Tool result: {c.parts[0].function_response.response}"
                serializable_history.append({"role": c.role, "content": text_content})

            return {"final_text": final_text, "updated_history": serializable_history, "steps": steps}

    return {
        "final_text": "I wasn't able to finish reasoning about this within the step limit.",
        "updated_history": conversation_history or [],
        "steps": steps,
    }


if __name__ == "__main__":
    # Quick smoke test
    result = run_agent("Which customers are most at risk of churning right now? Pick the top one and tell me why.")
    print("=== STEPS ===")
    for s in result["steps"]:
        print(f"- {s['tool']}({s['input']})")
    print()
    print("=== FINAL ANSWER ===")
    print(result["final_text"])