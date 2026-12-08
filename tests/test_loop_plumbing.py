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
        script = {
            1: [call(1, "profile_dataset", sample_rows=1), call(2, "record_hypothesis", statement="s", columns=["City"], evidence="e")],
            2: [call(3, "preview_repair", plan=plan)],
            3: [call(4, "apply_repair", preview_id=last.get("preview_id", "?"))],
            4: [call(5, "finish", summary="too early")],          # must be refused
            5: [call(6, "verify_repair", op_id=self.op_id)],
            6: [call(7, "update_hypothesis", hypothesis_id="H1", status="repaired", evidence="verified")],
            7: [call(8, "finish", summary="done")],
        }
        return {"role": "assistant", "content": f"turn {self.turn}", "tool_calls": script.get(self.turn, [])}


def main():
    ctx = ToolContext.from_dataframe(load_table("data/dirty/hospital.csv", "index"))
    ctx.agent_state = AgentState()
    msgs = run_agent(ctx, build_registry(), ScriptedLLM(), max_steps=10, verbose=False)
    tool_results = [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]
    assert "error" in tool_results[4], "finish should be refused while a repair is unverified"
    assert tool_results[5]["passed"] is True
    assert ctx.agent_state.finished and ctx.agent_state.step == 7
    print("loop plumbing OK:", len(tool_results), "tool calls; refused early finish; verified op; finished at step 7")


if __name__ == "__main__":
    main()
