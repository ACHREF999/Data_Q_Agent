"""Independent verification of a repair.

The verdict is computed by Python, not by the LLM:
  1. every logged change is actually present in the data,
  2. no cell differs from the original unless some active operation explains it,
  3. each declared postcondition holds (and we report whether it held already
     before the repair -- a postcondition that was never violated proves nothing),
  4. collateral check: strong relationships discovered in the ORIGINAL data must not
     get clearly worse. The agent writes its own postconditions, so they tend to
     restate what the repair does; this check is one the agent does not choose.
  5. format check: a repair must not rewrite most of a format that is common in a
     column (e.g. all 4-digit zip codes -> 5 digits). Errors are rare; a format many
     rows share is a convention of this data, even if another one looks more standard.

The same checks are run at preview time ("predicted verification"), so a plan
that would fail can be fixed before it is applied.
"""
from __future__ import annotations

import re

import pandas as pd
from pydantic import BaseModel

from tools.common import ToolError, value_shape
from tools.repair import Postcondition


MAX_EXAMPLES = 5

# collateral check
REFERENCE_MIN_CONFIDENCE = 0.95   # only strong dependencies of the original data are used as reference
COLLATERAL_MAX_SHARE = 0.2        # a relationship may get worse by at most 20% of the cells changed in its columns...
COLLATERAL_MIN_ROWS = 2           # ...and always by 2 rows (a row with two errors can legitimately do that)

# format check
FORMAT_MIN_SHARE = 0.05           # a format (value shape) used by >= 5% of a column's values is a convention...
FORMAT_MAX_REWRITE = 0.5          # ...and one repair may not rewrite half or more of its values...
FORMAT_MIN_CELLS = 20             # ...(ignoring rewrites of fewer than 20 cells)


def count_violations(df: pd.DataFrame, pc: Postcondition, scope_rows: pd.Index) -> tuple[int, int, list]:
    """Return (violations, units_checked, examples) for one postcondition.

    examples shows a few offending values (or dependency groups), so a failed
    check can be diagnosed: is the data wrong, or is the postcondition wrong?"""
    if pc.kind == "dependency_holds":
        cols = pc.lhs + [pc.rhs]
        data = df[cols]
        data = data[~data.isin(pc.ignore_values).any(axis=1)]
        if pc.scope == "affected_rows":
            keys = pd.MultiIndex.from_frame(df.loc[df.index.isin(scope_rows), pc.lhs])
            data = data[pd.MultiIndex.from_frame(data[pc.lhs]).isin(keys)]
        n_values = data.groupby(pc.lhs)[pc.rhs].nunique()
        bad = n_values[n_values > 1]
        examples = []
        for key in bad.index[:MAX_EXAMPLES]:
            key = key if isinstance(key, tuple) else (key,)
            mask = (data[pc.lhs] == pd.Series(key, index=pc.lhs)).all(axis=1)
            examples.append({"lhs": dict(zip(pc.lhs, key)),
                             pc.rhs: data.loc[mask, pc.rhs].value_counts().head(MAX_EXAMPLES).to_dict()})
        return int(len(bad)), int(len(n_values)), examples

    s = df[pc.column]
    if pc.scope == "affected_rows":
        s = s[s.index.isin(scope_rows)]
    s = s[~s.isin(pc.ignore_values)]
    if pc.kind == "matches_regex":
        bad = s[~s.map(lambda v: re.fullmatch(pc.regex, v) is not None)]
    elif pc.kind == "values_absent":
        bad = s[s.isin(pc.values)]
    else:
        raise ToolError(f"Unsupported postcondition {pc.kind}")
    examples = [{"value": v, "count": int(c)} for v, c in bad.value_counts().head(MAX_EXAMPLES).items()]
    return int(len(bad)), int(len(s)), examples


def describe_postcondition(pc: Postcondition) -> str:
    """Short human-readable form (the full value lists can be very long)."""
    if pc.kind == "dependency_holds":
        txt = f"dependency_holds {' + '.join(pc.lhs)} -> {pc.rhs}"
    elif pc.kind == "matches_regex":
        txt = f"matches_regex {pc.column} ~ {pc.regex}"
    else:
        shown = ", ".join(repr(v) for v in pc.values[:5]) + (f" ... (+{len(pc.values) - 5})" if len(pc.values) > 5 else "")
        txt = f"values_absent {pc.column}: {shown}"
    return f"{txt} [{pc.scope}]"


# ---------------------------------------------------------------- collateral check
def reference_dependencies(ctx) -> list[tuple[list[str], str]]:
    """Strong single-column dependencies of the ORIGINAL data, computed once per session."""
    if "reference_dependencies" not in ctx.cache:
        from tools.dependencies import discover_dependencies
        approx, exact, _ = discover_dependencies(ctx.original, list(ctx.original.columns), max_lhs_size=1,
                                                 min_confidence=REFERENCE_MIN_CONFIDENCE, min_support_rows=20,
                                                 ignore_values=[""])
        ctx.cache["reference_dependencies"] = [(d["lhs"], d["rhs"]) for d in approx + exact]
    return ctx.cache["reference_dependencies"]


def _inconsistent_rows(frame: pd.DataFrame, lhs: list[str], rhs: str) -> int:
    """Rows whose rhs differs from the most common rhs of their lhs group."""
    if frame.empty:
        return 0
    g = frame.groupby(lhs + [rhs], sort=False).size()
    return int(len(frame) - g.groupby(level=list(range(len(lhs)))).max().sum())


def _now_inconsistent(frame: pd.DataFrame, lhs: list[str], rhs: str, rows: pd.Index, k: int = 3) -> list:
    majority = frame.groupby(lhs)[rhs].agg(lambda v: v.value_counts().index[0]).rename("__majority")
    joined = frame.join(majority, on=lhs)
    bad = joined[(joined[rhs] != joined["__majority"]) & joined.index.isin(rows)]
    return list(bad.index[:k])


def collateral_check(ctx, plan, changes: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame) -> list[dict]:
    """Strong relationships (involving a repaired column) that got worse; passed=False if clearly worse.

    Empty cells and the values the plan itself declares as non-evidence (ignore_values)
    are left out on both sides: agreeing on a placeholder is not a relationship."""
    if changes.empty:
        return []
    placeholders = {""} | {v for op in plan.operations for v in op.ignore_values}
    per_column = changes["column"].value_counts()
    rows = pd.Index(changes["row_id"].unique())
    out = []
    for lhs, rhs in reference_dependencies(ctx):
        cols = lhs + [rhs]
        n_changed = int(sum(per_column.get(c, 0) for c in cols))
        if n_changed == 0:
            continue
        # only lhs groups containing a changed row (before or after) can change
        keys = pd.MultiIndex.from_frame(pd.concat([before.loc[rows, lhs], after.loc[rows, lhs]]).drop_duplicates())
        touched = pd.MultiIndex.from_frame(before[lhs]).isin(keys) | pd.MultiIndex.from_frame(after[lhs]).isin(keys)
        fb, fa = before.loc[touched, cols], after.loc[touched, cols]
        fb, fa = fb[~fb.isin(placeholders).any(axis=1)], fa[~fa.isin(placeholders).any(axis=1)]
        n_before, n_after = _inconsistent_rows(fb, lhs, rhs), _inconsistent_rows(fa, lhs, rhs)
        if n_after <= n_before:
            continue
        item = {"relationship": f"{' + '.join(lhs)} -> {rhs}", "inconsistent_rows_before": n_before,
                "inconsistent_rows_after": n_after, "cells_changed_in_these_columns": n_changed,
                "passed": n_after - n_before <= max(COLLATERAL_MIN_ROWS, COLLATERAL_MAX_SHARE * n_changed)}
        if not item["passed"]:
            item["example_changed_rows_now_inconsistent"] = _now_inconsistent(fa, lhs, rhs, rows)
        out.append(item)
    out.sort(key=lambda c: (c["passed"], -(c["inconsistent_rows_after"] - c["inconsistent_rows_before"])))
    return out[:8]


# ---------------------------------------------------------------- format check
def _shape_counts(ctx, column: str) -> pd.Series:
    """Value-shape counts of a column in the ORIGINAL data (empty cells left out), cached."""
    cache = ctx.cache.setdefault("shape_counts", {})
    if column not in cache:
        s = ctx.original[column]
        cache[column] = s[s != ""].map(value_shape).value_counts()
    return cache[column]


def format_check(ctx, plan, changes: pd.DataFrame) -> list[dict]:
    """Common formats that this repair rewrites wholesale; passed=False for each.

    Columns repaired only by fill_from_dependency are exempt (the group majority is the
    evidence there, and the collateral check covers it), and so are empty cells and the
    plan's declared placeholders (ignore_values)."""
    if changes.empty:
        return []
    kinds: dict[str, set] = {}
    placeholders = {""}
    for op in plan.operations:
        kinds.setdefault(op.column, set()).add(op.kind)
        placeholders |= set(op.ignore_values)
    out = []
    for col, g in changes.groupby("column"):
        if kinds.get(col) == {"fill_from_dependency"}:
            continue
        g = g[~g["old"].isin(placeholders)]
        old_shape, new_shape = g["old"].map(value_shape), g["new"].map(value_shape)
        rewritten = g[old_shape != new_shape]
        if rewritten.empty:
            continue
        counts = _shape_counts(ctx, col)
        n_column = int(counts.sum())
        for shape, grp in rewritten.groupby(old_shape[old_shape != new_shape]):
            n_shape, n = int(counts.get(shape, 0)), len(grp)
            if n >= FORMAT_MIN_CELLS and n_shape >= FORMAT_MIN_SHARE * n_column and n >= FORMAT_MAX_REWRITE * n_shape:
                ex = grp.iloc[0]
                out.append({"column": col, "format": shape, "values_with_this_format": n_shape,
                            "share_of_column": round(n_shape / max(n_column, 1), 3),
                            "rewritten_by_this_repair": n, "example": f"{ex['old']!r} -> {ex['new']!r}",
                            "passed": False})
    return out


FORMAT_HELP = ("format_check failed: this repair rewrites most values of a format that is common in the column "
               "(see share_of_column). Errors are rare; a format shared by many rows is a convention of THIS data, "
               "even if another format looks more standard to you. Repair only rare variants; do not 'standardize' "
               "a common format.")


# ---------------------------------------------------------------- shared evaluation
def _with_changes(df: pd.DataFrame, changes: pd.DataFrame, column: str) -> pd.DataFrame:
    """Copy of df with the change log applied (column='new') or reverted (column='old')."""
    out = df.copy()
    for col, g in changes.groupby("column"):
        out.loc[g["row_id"], col] = g[column].values
    return out


def evaluate_checks(ctx, plan, changes: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame):
    """Postconditions (before vs after), collateral and format checks.
    Returns (results, collateral, formats, ok)."""
    scope = pd.Index(changes["row_id"].unique())
    results = []
    for pc in plan.postconditions:
        v_after, checked, examples = count_violations(after, pc, scope)
        v_before, _, _ = count_violations(before, pc, scope)
        r = {"check": describe_postcondition(pc), "violations_before": v_before, "violations_after": v_after,
             "passed": v_after <= pc.max_violations,
             "vacuous": v_before <= pc.max_violations}   # it already held: proves little
        if not r["passed"]:
            r["units_checked"] = checked
            r["violating_examples_after"] = examples
        results.append(r)
    collateral = collateral_check(ctx, plan, changes, before, after)
    formats = format_check(ctx, plan, changes)
    ok = all(r["passed"] for r in results) and all(c["passed"] for c in collateral) and not formats
    return results, collateral, formats, ok


COLLATERAL_HELP = ("collateral_check failed: this repair made another strong relationship in the data clearly worse "
                   "(see example_changed_rows_now_inconsistent), a sign that some changes are wrong, e.g. the "
                   "dependency used is not real or the wrong side of a conflict is being changed.")


def predict_verification(ctx, plan, changes: pd.DataFrame) -> dict:
    """What apply_repair's verification would say, computed without changing anything."""
    results, collateral, formats, ok = evaluate_checks(ctx, plan, changes, ctx.df, _with_changes(ctx.df, changes, "new"))
    out = {"would_pass": ok}
    failing = [r for r in results if not r["passed"]]
    if failing:
        out["failing_postconditions"] = failing
    bad = [c for c in collateral if not c["passed"]]
    if bad:
        out["failing_collateral_check"] = bad
        out["collateral_help"] = COLLATERAL_HELP
    if formats:
        out["failing_format_check"] = formats
        out["format_help"] = FORMAT_HELP
    return out


# ---------------------------------------------------------------- verification of an applied operation
def run_verification(ctx, op_id: str) -> dict:
    """Python-computed verdict for one applied operation; updates its status."""
    op = ctx.operations.get(op_id)
    if op is None:
        raise ToolError(f"Unknown operation '{op_id}'.")
    if op.status == "rolled_back":
        raise ToolError("Operation was rolled back; nothing to verify.")
    ch = op.changes

    # 1. logged changes are present
    present = sum(int((ctx.df.loc[g["row_id"], col].values == g["new"].values).sum()) for col, g in ch.groupby("column"))

    # 2. no unexplained changes anywhere in the table
    diff = (ctx.df != ctx.original).stack()
    changed_cells = set(diff[diff].index)
    explained = set()
    for o in ctx.active_operations():
        explained |= set(zip(o.changes["row_id"], o.changes["column"]))
    unexplained = changed_cells - explained

    # 3 + 4. postconditions and collateral check, before vs after this operation
    results, collateral, formats, checks_ok = evaluate_checks(ctx, op.plan, ch, _with_changes(ctx.df, ch, "old"), ctx.df)

    passed = present == len(ch) and not unexplained and checks_ok
    op.status = "verified" if passed else "verification_failed"
    op.verification = {"passed": passed, "postconditions": results, "collateral_check": collateral,
                       "format_check": formats}
    out = {"passed": passed, "changes_present": f"{present}/{len(ch)}",
           "unexplained_changes_in_table": len(unexplained), "postconditions": results,
           "collateral_check": collateral or "passed: no strong relationship in the data got worse",
           "format_check": formats or "passed: no common format was rewritten"}
    if not passed:
        out["next"] = ("Verification FAILED. If the data is still wrong, apply a corrective repair (failed repairs "
                       "are re-checked automatically after every new repair); if the plan or its postconditions "
                       "are wrong, rollback_repair and preview a corrected plan. "
                       "Repairs that are not verified when the session ends are rolled back automatically.")
        if any(not c["passed"] for c in collateral):
            out["collateral_help"] = COLLATERAL_HELP
        if formats:
            out["format_help"] = FORMAT_HELP
    else:
        if any(r["vacuous"] for r in results):
            out["note"] = "Some postconditions already held before the repair, so they do not demonstrate an improvement."
        # a verified repair resolves its hypothesis; saves the agent a turn
        state = getattr(ctx, "agent_state", None)
        h = state.hypotheses.get(op.plan.hypothesis_id) if state is not None else None
        if h is not None:
            h.status = "repaired"
            h.evidence.append(f"{op_id} passed verification ({present} cells changed).")
            out["hypothesis"] = (f"{h.id} marked 'repaired' automatically (no need to call update_hypothesis). "
                                 "If it covers more than this repair, set it back to 'open'.")
    return out


def reverify_failed(ctx, exclude: str) -> list[dict]:
    """Re-check repairs that failed verification: a later corrective repair may have fixed them."""
    out = []
    for op in list(ctx.operations.values()):
        if op.op_id != exclude and op.status == "verification_failed":
            res = run_verification(ctx, op.op_id)
            out.append({"op_id": op.op_id, "passed": res["passed"]} if res["passed"] else
                       {"op_id": op.op_id, "passed": False,
                        "still_failing": [r["check"] for r in res["postconditions"] if not r["passed"]] +
                                         [c["relationship"] for c in op.verification["collateral_check"] if not c["passed"]] +
                                         [f"format {f['format']} in {f['column']}" for f in op.verification["format_check"]]})
    return out


class VerifyRepairArgs(BaseModel):
    op_id: str


def verify_repair(ctx, args: VerifyRepairArgs) -> dict:
    """Re-verify an operation, e.g. after a corrective repair (apply_repair already verifies once)."""
    return {"op_id": args.op_id, **run_verification(ctx, args.op_id)}
