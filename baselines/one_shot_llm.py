"""Baseline 2: one-shot LLM cleaning.

The LLM receives a precomputed profile (dataset + every column) and must answer
ONCE with a list of repair operations. Same LLM, same operation language, same
executor as the agent -- but no iterative investigation, no hypotheses, no
verification, no chance to look again.
"""
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from tools.registry import ToolRegistry, serialize_result
from tools.repair import RepairOperation, RepairPlan, compute_changes

PROMPT = """You are a data-cleaning system. Below is a profile of a tabular dataset (all values are strings).
Propose repairs as JSON: {{"operations": [ ... ]}} where each operation follows this schema:
{schema}

Only propose repairs you are confident about. Never guess: do not fix a value, or fill a missing one, unless you
can say what the correct value is and why. A clear majority among rows that must agree (a dependency) is evidence,
not a guess.
Respond with the JSON object only.

PROFILE:
{profile}
"""


def run_one_shot(ctx, reg: ToolRegistry, llm, verbose: bool = True) -> dict:
    profile = {"dataset": reg.call("profile_dataset", ctx, sample_rows=8),
               "columns": [p for i in range(0, ctx.df.shape[1], 6)
                           for p in reg.call("profile_column", ctx, columns=list(ctx.df.columns[i:i + 6]), top_k=10)["profiles"]]}
    schema = json.dumps(RepairOperation.model_json_schema())
    prompt = PROMPT.format(schema=schema, profile=serialize_result(profile, max_chars=60000))
    reply = llm.chat([{"role": "user", "content": prompt}])
    text = reply["content"]
    match = re.search(r"\{.*\}", text, re.S)
    ops, rejected = [], []
    if match:
        try:
            raw_ops = json.loads(match.group(0)).get("operations", [])
        except json.JSONDecodeError:
            raw_ops = []
        for raw in raw_ops:
            try:
                ops.append(RepairOperation.model_validate(raw))
            except ValidationError as e:
                rejected.append({"op": raw, "error": str(e)[:200]})
    applied = 0
    for op in ops:   # applied one by one so one bad op does not block the others
        try:
            plan = RepairPlan(hypothesis_id="one_shot", rationale="one-shot", operations=[op],
                              postconditions=[{"kind": "values_absent", "column": op.column, "values": ["\x00"]}])
            changes = compute_changes(ctx.df, plan)
        except Exception as e:  # e.g. unknown column
            rejected.append({"op": op.model_dump(), "error": str(e)[:200]})
            continue
        for col, g in changes.groupby("column"):
            ctx.df.loc[g["row_id"], col] = g["new"].values
        applied += len(changes)
    if verbose:
        print(f"one-shot: {len(ops)} valid operations, {len(rejected)} rejected, {applied} cells changed")
    return {"raw_reply": text, "n_operations": len(ops), "rejected": rejected, "cells_changed": applied}
