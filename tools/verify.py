"""Independent verification of an applied repair.

The verdict is computed by Python, not by the LLM:
  1. every logged change is actually present in the data,
  2. no cell differs from the original unless some active operation explains it,
  3. each declared postcondition holds (and we report whether it held already
     before the repair -- a postcondition that was never violated proves nothing).
"""
from __future__ import annotations

import re

import pandas as pd
from pydantic import BaseModel

from tools.common import ToolError
from tools.repair import Postcondition


def count_violations(df: pd.DataFrame, pc: Postcondition, scope_rows: pd.Index) -> tuple[int, int]:
    """Return (violations, units_checked) for one postcondition."""
    if pc.kind == "dependency_holds":
        cols = pc.lhs + [pc.rhs]
        data = df[cols]
        data = data[~data.isin(pc.ignore_values).any(axis=1)]
        if pc.scope == "affected_rows":
            keys = pd.MultiIndex.from_frame(df.loc[df.index.isin(scope_rows), pc.lhs])
            data = data[pd.MultiIndex.from_frame(data[pc.lhs]).isin(keys)]
        n_values = data.groupby(pc.lhs)[pc.rhs].nunique()
        return int((n_values > 1).sum()), int(len(n_values))

    s = df[pc.column]
    if pc.scope == "affected_rows":
        s = s[s.index.isin(scope_rows)]
    s = s[~s.isin(pc.ignore_values)]
    if pc.kind == "matches_regex":
        ok = s.map(lambda v: re.fullmatch(pc.regex, v) is not None)
        return int((~ok).sum()), int(len(s))
    if pc.kind == "values_absent":
        return int(s.isin(pc.values).sum()), int(len(s))
    raise ToolError(f"Unsupported postcondition {pc.kind}")


class VerifyRepairArgs(BaseModel):
    op_id: str


def verify_repair(ctx, args: VerifyRepairArgs) -> dict:
    op = ctx.operations.get(args.op_id)
    if op is None:
        raise ToolError(f"Unknown operation '{args.op_id}'.")
    if op.status == "rolled_back":
        raise ToolError("Operation was rolled back; nothing to verify.")
    ch = op.changes
    scope = pd.Index(ch["row_id"].unique())

    # 1. logged changes are present
    present = sum(int((ctx.df.loc[g["row_id"], col].values == g["new"].values).sum()) for col, g in ch.groupby("column"))

    # 2. no unexplained changes anywhere in the table
    diff = (ctx.df != ctx.original).stack()
    changed_cells = set(diff[diff].index)
    explained = set()
    for o in ctx.active_operations():
        explained |= set(zip(o.changes["row_id"], o.changes["column"]))
    unexplained = changed_cells - explained

    # 3. postconditions, before vs after this operation
    before = ctx.df.copy()
    for col, g in ch.groupby("column"):
        before.loc[g["row_id"], col] = g["old"].values
    results = []
    for pc in op.plan.postconditions:
        v_after, checked = count_violations(ctx.df, pc, scope)
        v_before, _ = count_violations(before, pc, scope)
        results.append({
            "postcondition": pc.model_dump(exclude_defaults=True),
            "violations_before": v_before,
            "violations_after": v_after,
            "units_checked": checked,
            "passed": v_after <= pc.max_violations,
            "vacuous": v_before <= pc.max_violations,   # it already held: proves little
        })

    passed = present == len(ch) and not unexplained and all(r["passed"] for r in results)
    op.status = "verified" if passed else "verification_failed"
    op.verification = {"passed": passed, "postconditions": results}
    out = {
        "op_id": args.op_id,
        "passed": passed,
        "changes_present": f"{present}/{len(ch)}",
        "unexplained_changes_in_table": len(unexplained),
        "postconditions": results,
    }
    if not passed:
        out["next"] = "Verification failed: inspect, then rollback_repair or apply a corrective repair and verify again."
    elif any(r["vacuous"] for r in results):
        out["note"] = "Some postconditions already held before the repair, so they do not demonstrate an improvement."
    return out
