"""Checks the agent loop mechanics with a scripted fake LLM (no API key needed).

    python -m tests.test_loop_plumbing
"""
import json

from agent.loop import run_agent
from agent.state import AgentState
from tools import build_registry
from tools.context import ToolContext
from tools.data import load_table


def call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedLLM:
    """Replays a fixed list of turns; uses the previous tool result to fill ids."""

    def __init__(self):
        self.turn = 0
        self.op_id = None

    def chat(self, messages, tools):
        self.turn += 1
        last = json.loads(messages[-1]["content"]) if messages[-1]["role"] == "tool" else {}
        self.op_id = last.get("op_id", self.op_id)
        plan = {"hypothesis_id": "H1", "rationale": "test",
                "operations": [{"kind": "fill_from_dependency", "column": "City", "lhs": ["ZipCode"]}],
                "postconditions": [{"kind": "dependency_holds", "lhs": ["ZipCode"], "rhs": "City"}]}
        bad_plan = {"hypothesis_id": "H2", "rationale": "test",   # its postcondition cannot hold -> fails verification
                    "operations": [{"kind": "set_value", "column": "State", "row_ids": ["1"], "value": "zz"}],
                    "postconditions": [{"kind": "values_absent", "column": "State", "values": ["zz"]}]}
        script = {
            1: [call(1, "profile_dataset", sample_rows=99),       # over the limit: clamped, not an error
                call(2, "record_hypothesis", statement="s", columns=["City"], evidence="e"),
                call(3, "record_hypothesis", statement="s2", columns=["State"], evidence="e")],
            2: [call(4, "preview_repair", plan=plan)],
            3: [call(5, "apply_repair", preview_id=last.get("preview_id", "?"))],   # verified automatically
            4: [call(6, "preview_repair", plan=bad_plan)],
            5: [call(7, "apply_repair", preview_id=last.get("preview_id", "?"))],   # fails verification
            6: [call(8, "finish", summary="too early")],          # refused: failed op + open hypothesis
        }
        return {"role": "assistant", "content": f"turn {self.turn}", "tool_calls": script.get(self.turn, [])}


def main():
    ctx = ToolContext.from_dataframe(load_table("data/dirty/hospital.csv", "index"))
    ctx.agent_state = AgentState()
    msgs = run_agent(ctx, build_registry(), ScriptedLLM(), max_steps=20, verbose=False)
    res = [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]
    assert res[0]["arguments_adjusted"] and "error" not in res[0], "over-limit argument should be clamped"
    assert res[4]["status"] == "verified" and res[4]["verification"]["passed"], "apply should verify automatically"
    assert ctx.agent_state.hypotheses["H1"].status == "repaired", "verified repair should mark its hypothesis"
    assert res[6]["status"] == "verification_failed"
    assert "error" in res[7], "finish should be refused while a repair failed verification"
    rolled = ctx.agent_state.auto_rolled_back
    assert [r["op_id"] for r in rolled] == [res[6]["op_id"]], f"failed op should be rolled back at the end: {rolled}"
    assert ctx.df.loc["1", "State"] != "zz", "the unverified change must not survive the session"
    verified = [o for o in ctx.operations.values() if o.status == "verified"]
    assert len(verified) == 1 and (ctx.df != ctx.original).values.sum() == len(verified[0].changes)
    print("loop plumbing OK:", len(res), "tool calls; clamped args; auto-verify; refused finish; failed repair rolled back at end")


class RepeatingLLM:
    """Calls the same lookup over and over, like the real model when unsure."""

    def __init__(self):
        self.turn = 0

    def chat(self, messages, tools):
        self.turn += 1
        return {"role": "assistant", "content": "",
                "tool_calls": [call(self.turn, "query_rows", conditions=[], limit=1)]}


def test_loop_nudge():
    ctx = ToolContext.from_dataframe(load_table("data/dirty/hospital.csv", "index"))
    ctx.agent_state = AgentState()
    msgs = run_agent(ctx, build_registry(), RepeatingLLM(), max_steps=12, verbose=False)
    nudges = [m for m in msgs if m["role"] == "user" and "times in a row" in m["content"]]
    assert len(nudges) == 2 and "5 times" in nudges[0]["content"] and "10 times" in nudges[1]["content"], nudges
    print("loop nudge OK: after 5 and 10 identical lookups in a row")


if __name__ == "__main__":
    main()
    test_loop_nudge()
