"""Check your LLM configuration before running the agent.

    python scripts/check_llm.py            # list models, test tool calling with DQ_LLM_MODEL
    python scripts/check_llm.py --list     # only list the models your key can use
    python scripts/check_llm.py --reasoning  # 2 requests through the agent's client: does the
                                             # model think (DQ_LLM_REASONING) and accept its
                                             # reasoning sent back with a tool result?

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
    ap.add_argument("--reasoning", action="store_true")
    a = ap.parse_args()
    load_dotenv()
    if a.reasoning:
        check_reasoning()
        return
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


def check_reasoning() -> None:
    """Two requests through the agent's own client: tool call, then tool result sent back."""
    import json
    from agent.llm import LLMClient

    llm = LLMClient()
    print(f"Model: {llm.model} | DQ_LLM_REASONING={llm.reasoning!r}")
    tool = {"type": "function", "function": {
        "name": "get_distinct_values", "description": "Distinct values of a column with their counts.",
        "parameters": {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}}}
    messages = [{"role": "user", "content": "A table has a column 'City'. Use the tool to look at its distinct "
                 "values, then tell me in one sentence which value looks like a typo."}]
    r1 = llm.chat(messages, [tool])
    print(f"\n[1] finish={llm.last_finish_reason} tool_calls={len(r1.get('tool_calls') or [])} "
          f"reasoning_chars={len(r1.get('reasoning') or '')} reasoning_details={len(r1.get('reasoning_details') or [])}")
    if r1.get("reasoning"):
        print("    thinking:", r1["reasoning"][:400].replace("\n", " "))
    if not r1.get("tool_calls"):
        print("The model did not call the tool; stopping.")
        return
    call = r1["tool_calls"][0]
    messages += [r1, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(
        {"items": [{"value": "birmingham", "count": 17}, {"value": "birmingxam", "count": 1}]})}]
    r2 = llm.chat(messages, [tool])
    print(f"\n[2] finish={llm.last_finish_reason} answer: {r2['content'][:300]}")
    print(f"\nusage: {llm.usage}")
    if llm.usage["reasoning_tokens"] or r1.get("reasoning") or r1.get("reasoning_details"):
        print("OK: the model reasons, and accepted its reasoning sent back with the tool result.")
    else:
        print("No reasoning came back: the model/provider ignores the setting (or reasoning is hidden).")


if __name__ == "__main__":
    main()
