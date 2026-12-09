"""Run a cleaning method on one or more datasets, then evaluate it.

    python run.py --method agent --dataset hospital
    python run.py --method fixed --dataset all
    python run.py --method one_shot --dataset beers

Isolation of ground truth: the cleaning method only receives data/dirty/<name>.csv.
data/ground_truth/<name>.csv is read here only AFTER the method has finished.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.report import write_report
from agent.state import AgentState
from evaluation.evaluate import evaluate
from tools import build_registry
from tools.context import ToolContext
from tools.data import load_table, save_table

DATASETS = ["hospital", "flights", "beers", "rayyan", "tax", "soccer"]
ID_COLUMN = "index"   # benchmark row identifier; the agent sees it as row_id, never as data


def run_one(method: str, name: str, max_steps: int, out_root: Path) -> dict:
    out = out_root / method / name
    out.mkdir(parents=True, exist_ok=True)
    dirty = load_table(f"data/dirty/{name}.csv", ID_COLUMN)
    ctx = ToolContext.from_dataframe(dirty)
    t0 = time.time()
    extra: dict = {}

    if method == "agent":
        from agent.llm import LLMClient
        from agent.loop import run_agent
        llm = LLMClient()
        llm.max_requests = max_steps     # never more requests than turns, even with retries
        ctx.agent_state = AgentState()
        run_agent(ctx, build_registry(), llm, max_steps=max_steps, trace_path=str(out / "trace.jsonl"))
        extra = {"llm_usage": llm.usage, "model": llm.model, "temperature": llm.temperature,
                 "reasoning": llm.reasoning}
    elif method == "fixed":
        from baselines.fixed_pipeline import run_fixed_pipeline
        extra = run_fixed_pipeline(ctx, build_registry(include_agent_tools=False))
    elif method == "one_shot":
        from agent.llm import LLMClient
        from baselines.one_shot_llm import run_one_shot
        llm = LLMClient()
        extra = run_one_shot(ctx, build_registry(include_agent_tools=False), llm)
        extra.update(llm_usage=llm.usage, model=llm.model, temperature=llm.temperature,
                     reasoning=llm.reasoning)
    else:
        raise ValueError(method)
    seconds = round(time.time() - t0, 1)
    save_table(ctx.df, str(out / "repaired.csv"), ID_COLUMN)

    # ---- evaluation (ground truth enters here, after cleaning is over)
    clean = load_table(f"data/ground_truth/{name}.csv", ID_COLUMN)
    flagged = None
    if ctx.agent_state is not None:
        flagged = {(r, c) for f in ctx.agent_state.flags for r in f.row_ids for c in f.columns}
    metrics = evaluate(dirty, ctx.df, clean, flagged)
    metrics.update(method=method, dataset=name, seconds=seconds)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(extra, indent=2, default=str), encoding="utf-8")
    if ctx.agent_state is not None:
        write_report(ctx, metrics, str(out / "report.md"))
    print(f"\n== {method} / {name}: repair P={metrics['repair_precision']} R={metrics['repair_recall']} "
          f"F1={metrics['repair_f1']} | changed={metrics['changed_cells']} errors={metrics['error_cells']} "
          f"damaged={metrics['damaged_correct_cells']} ({seconds}s)")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["agent", "fixed", "one_shot"], required=True)
    ap.add_argument("--dataset", default="hospital", help=f"one of {DATASETS} or 'all'")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    names = DATASETS if a.dataset == "all" else [a.dataset]
    for name in names:
        run_one(a.method, name, a.max_steps, Path(a.out))


if __name__ == "__main__":
    main()
