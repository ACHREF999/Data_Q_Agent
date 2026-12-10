"""The agent loop.

There is no cleaning pipeline here. Each turn: send the conversation to the LLM,
execute whatever tools it chose, return the results. The LLM decides what to
investigate, when to repair, when to flag, and when to stop.

The loop only adds:
  * a turn budget (with a warning near the end),
  * a nudge when the same investigation tool is called many times in a row,
  * trimming of old tool outputs and old reasoning so the context stays bounded
    (the agent can call get_notebook to recover its state),
  * a full trace on disk for analysis and the report.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from agent.llm import MalformedToolCall
from agent.prompts import SYSTEM_PROMPT, task_message
from tools.repair import rollback_unverified
from tools.registry import ToolRegistry, serialize_result

KEEP_FULL_TOOL_RESULTS = 8
TRIMMED_CHARS = 400
KEEP_REASONING_TURNS = 3       # the model's thinking is sent back for the most recent turns only
REASONING_LOG_CHARS = 2000
REASONING_KEYS = ("reasoning", "reasoning_details")
# a model unsure what to do next tends to repeat the same lookup; after this many identical
# investigation calls in a row the loop asks it to take stock (it decides what to do, not the loop)
LOOP_NUDGE_AFTER = 5
INVESTIGATION_TOOLS = {"profile_dataset", "profile_column", "get_distinct_values", "query_rows", "group_summary",
                       "find_dependencies", "check_dependency", "find_similar_values"}


def _loop_nudge(name: str, n: int) -> str:
    return (f"You have called {name} {n} times in a row. Pause and take stock: what have these calls established? "
            "Then act on it: record or update a hypothesis, preview a repair, flag the issue for a human "
            "(flag_for_human accepts row filters), or move on to another question. If you are checking groups "
            "one by one, group_summary answers that in one call.")


def _trim_old_results(messages: list[dict]) -> list[dict]:
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    old = set(tool_idx[:-KEEP_FULL_TOOL_RESULTS])
    # older thinking is dropped whole (never edited): it keeps the context bounded,
    # while the current plan stays visible to the model
    asst_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    old_reasoning = set(asst_idx[:-KEEP_REASONING_TURNS])
    out = []
    for i, m in enumerate(messages):
        if i in old and len(m["content"]) > TRIMMED_CHARS:
            m = {**m, "content": m["content"][:TRIMMED_CHARS] + " ...[old result trimmed; re-run the tool or call get_notebook]"}
        elif i in old_reasoning and any(k in m for k in REASONING_KEYS):
            m = {k: v for k, v in m.items() if k not in REASONING_KEYS}
        out.append(m)
    return out


def run_agent(ctx, registry: ToolRegistry, llm, max_steps: int = 50, trace_path: str | None = None, verbose: bool = True) -> list[dict]:
    state = ctx.agent_state
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps)},
        {"role": "user", "content": task_message(len(ctx.df), list(ctx.df.columns))},
    ]
    tools = registry.schemas()
    trace = open(trace_path, "w", encoding="utf-8") if trace_path else None
    idle_turns = 0
    streak_name, streak, nudged_at = None, 0, 0

    def log(record: dict) -> None:
        if trace:
            trace.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            trace.flush()

    try:
        for step in range(1, max_steps + 1):
            state.step = step
            if step == max_steps - 3:
                messages.append({"role": "user", "content": "Only 3 turns left. Repairs that are not verified will be rolled "
                                 "back automatically. Set a final status on every hypothesis and call finish."})
            t0 = time.time()
            try:
                reply = llm.chat(_trim_old_results(messages), tools)
            except MalformedToolCall as e:
                # tell the agent and let it try again rather than crashing the run
                note = (f"Your last tool call was malformed and rejected by the API: {e}. "
                        f"Call tools by their exact names: {registry.names()}.")
                messages.append({"role": "user", "content": note})
                log({"step": step, "type": "malformed_tool_call", "detail": str(e)})
                print(f"\n[{step}] malformed tool call, asking the agent to retry")
                continue
            except Exception as e:
                # unrecoverable (quota, auth...): stop cleanly so results are still saved
                state.stop_reason = f"LLM error: {type(e).__name__}: {e}"
                log({"step": step, "type": "llm_error", "detail": state.stop_reason})
                print(f"\n[{step}] stopping: {state.stop_reason[:300]}")
                break
            messages.append(reply)
            calls = reply.get("tool_calls") or []
            reasoning = reply.get("reasoning") or ""
            log({"step": step, "type": "assistant", "content": reply["content"],
                 "reasoning": reasoning[:REASONING_LOG_CHARS],
                 "finish_reason": getattr(llm, "last_finish_reason", None),
                 "tool_calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in calls],
                 "seconds": round(time.time() - t0, 1)})
            if verbose and reasoning:
                print(f"\n[{step}] (thinking) {reasoning[:300]}")
            if verbose and reply["content"]:
                print(f"\n[{step}] {reply['content'][:600]}")

            if not calls:
                idle_turns += 1
                if idle_turns >= 3:
                    break
                messages.append({"role": "user", "content": "Continue the investigation using tools, or call finish if you are done."})
                continue
            idle_turns = 0

            for call in calls:
                name, args = call["function"]["name"], call["function"]["arguments"]
                result = registry.execute(name, args, ctx)
                if call is calls[-1]:   # a visible clock helps the agent pace itself (first key: survives truncation)
                    result = {"turn": f"{step} of {max_steps} used", **result}
                content = serialize_result(result)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
                log({"step": step, "type": "tool", "name": name, "arguments": args, "result": content})
                if verbose:
                    flag = "ERROR " if "error" in result else ""
                    print(f"    -> {name}({args[:160]}) {flag}{content[:160]}")
                if name == streak_name:
                    streak += 1
                else:
                    streak_name, streak, nudged_at = name, 1, 0
            if state.finished:
                break
            if streak_name in INVESTIGATION_TOOLS and streak >= LOOP_NUDGE_AFTER and streak - nudged_at >= LOOP_NUDGE_AFTER:
                nudged_at = streak
                messages.append({"role": "user", "content": _loop_nudge(streak_name, streak)})
                log({"step": step, "type": "loop_nudge", "tool": streak_name, "repeats": streak})
                if verbose:
                    print(f"    [nudge] {streak_name} x{streak} in a row")
    finally:
        # safety net: changes that never passed verification do not reach the output
        state.auto_rolled_back = rollback_unverified(ctx)
        if state.auto_rolled_back:
            log({"step": state.step, "type": "auto_rollback", "detail": state.auto_rolled_back})
            print(f"[end] rolled back unverified repairs: {state.auto_rolled_back}")
        if trace:
            trace.close()
    return messages
