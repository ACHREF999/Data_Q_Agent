"""Baseline 1: a fixed rule-based pipeline using the SAME tools as the agent.

Because the tools are identical, the difference between this baseline and the
agent measures exactly what autonomous investigation adds: deciding what to look
at, judging evidence, rejecting false patterns, abstaining, and verifying.

Fixed recipe (no LLM, no judgement):
  1. placeholders = non-numeric values recurring in >= 3 columns
  2. every approximate dependency (confidence >= 0.9) -> majority-vote repair
  3. every normalization cluster -> map variants to the most frequent variant
"""
from __future__ import annotations

from tools.registry import ToolRegistry


def run_fixed_pipeline(ctx, reg: ToolRegistry, min_confidence: float = 0.9, verbose: bool = True) -> dict:
    ctx.verify_repairs = False   # by design: no judgement, no verification (it never verified its repairs)
    prof = reg.call("profile_dataset", ctx, sample_rows=0)
    placeholders = [r["value"] for r in prof["values_recurring_across_columns"] if r["n_columns"] >= 3]
    log = {"placeholders": placeholders, "dependency_repairs": [], "normalization_repairs": []}

    def apply(plan: dict) -> int:
        p = reg.call("preview_repair", ctx, plan=plan)
        if p["n_cells_changed"]:
            reg.call("apply_repair", ctx, preview_id=p["preview_id"])
        return p["n_cells_changed"]

    deps = reg.call("find_dependencies", ctx, ignore_values=placeholders, min_confidence=min_confidence, limit=100)
    for d in deps["approximate_dependencies"]:
        n = apply({
            "hypothesis_id": "baseline", "rationale": "fixed rule: approximate FD majority vote",
            "operations": [{"kind": "fill_from_dependency", "column": d["rhs"], "lhs": d["lhs"], "ignore_values": placeholders}],
            "postconditions": [{"kind": "dependency_holds", "lhs": d["lhs"], "rhs": d["rhs"], "ignore_values": placeholders}],
        })
        log["dependency_repairs"].append({"dependency": f"{d['lhs']} -> {d['rhs']}", "cells": n})

    for col in ctx.df.columns:
        res = reg.call("find_similar_values", ctx, column=col, method="normalized_key", ignore_values=placeholders, limit=50)
        mapping = {}
        for cl in res["clusters"]["items"]:
            target = cl["variants"][0]["value"]
            for v in cl["variants"][1:]:
                mapping[v["value"]] = target
        if mapping:
            n = apply({
                "hypothesis_id": "baseline", "rationale": "fixed rule: normalization variants",
                "operations": [{"kind": "map_values", "column": col, "mapping": mapping}],
                "postconditions": [{"kind": "values_absent", "column": col, "values": list(mapping)}],
            })
            log["normalization_repairs"].append({"column": col, "cells": n})
    if verbose:
        print(f"fixed pipeline: {sum(r['cells'] for r in log['dependency_repairs'])} dependency cells, "
              f"{sum(r['cells'] for r in log['normalization_repairs'])} normalization cells")
    return log
