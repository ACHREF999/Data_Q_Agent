"""Check your LLM configuration before running the agent.

    python scripts/check_llm.py            # list models, test tool calling with DQ_LLM_MODEL
    python scripts/check_llm.py --list     # only list the models your key can use

Reads DQ_LLM_BASE_URL / DQ_LLM_API_KEY / DQ_LLM_MODEL from .env or the environment.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.llm import load_dotenv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    load_dotenv()
    from openai import OpenAI

    key = os.environ.get("DQ_LLM_API_KEY")
    if not key:
        sys.exit("DQ_LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    client = OpenAI(base_url=os.environ.get("DQ_LLM_BASE_URL") or None, api_key=key)

    try:
        names = sorted(m.id for m in client.models.list())
        print(f"Your key can use {len(names)} models:")
        for n in names:
            print("  ", n)
    except Exception as e:
        print(f"Could not list models ({type(e).__name__}: {e}). Check the key and base URL.")
        if a.list:
            return
    if a.list:
        return

    model = os.environ.get("DQ_LLM_MODEL")
    if not model:
        sys.exit("\nSet DQ_LLM_MODEL in .env to one of the models above, then run this again.")
    tool = {"type": "function", "function": {
        "name": "get_distinct_values", "description": "Distinct values of a column.",
        "parameters": {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}}}
    print(f"\nTesting tool calling with '{model}' ...")
    resp = client.chat.completions.create(
        model=model, tools=[tool], tool_choice="auto",
        messages=[{"role": "user", "content": "Use the tool to look at the distinct values of the column 'City'."}])
    calls = resp.choices[0].message.tool_calls
    if calls:
        print(f"OK: the model called {calls[0].function.name}({calls[0].function.arguments}). Ready to run the agent.")
    else:
        print("The model answered without calling the tool. Pick a model that supports tool/function calling.")


if __name__ == "__main__":
    main()
