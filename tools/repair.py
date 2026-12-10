"""Controlled data modification: preview -> apply -> (verify) -> rollback.

The LLM describes a repair as a RepairPlan: a closed set of operation kinds with
validated parameters. No LLM-generated code is ever executed.

Rules enforced here (not just requested in the prompt):
  * every plan is tied to a recorded hypothesis (when an agent is running),
  * every plan declares postconditions covering every column it changes,
  * nothing is applied without a preview, and a preview computed on an older
    version of the data is rejected,
  * rows are never deleted; only cell values change; every change is logged.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from tools.common import ToolError, require_columns, string_similarity
from tools.conditions import RowCondition, build_mask
from tools.context import Operation, Preview


# ---------------------------------------------------------------- contracts
class Transform(BaseModel):
    op: Literal["strip", "lower", "upper", "title", "collapse_whitespace", "remove_chars", "regex_replace"]
    chars: str | None = Field(None, description="for remove_chars")
    pattern: str | None = Field(None, description="for regex_replace (Python regex)")
    replacement: str = Field("", description="for regex_replace; \\1 = group")

    @model_validator(mode="after")
    def _check(self):
        if self.op == "remove_chars" and not self.chars:
            raise ValueError("remove_chars needs 'chars'")
        if self.op == "regex_replace":
            if not self.pattern:
                raise ValueError("regex_replace needs 'pattern'")
            re.compile(self.pattern)
        return self


class RepairOperation(BaseModel):
    kind: Literal["map_values", "transform", "fill_from_dependency", "set_value"] = Field(
        description="map_values: {old:new}. transform: string transforms. fill_from_dependency: "
        "set column to the clear majority of its lhs group. set_value: constant on selected rows.")
    column: str
    where: list[RowCondition] = Field(default_factory=list, description="optional row filters (AND)")
    row_ids: list[str] | None = None
    mapping: dict[str, str] | None = None
    transforms: list[Transform] | None = None
    lhs: list[str] | None = Field(None, description="fill_from_dependency only")
    min_majority_share: float = Field(0.6, ge=0.6, le=1.0, description="fill_from_dependency only: at least 0.6 "
                                      "(the default). It can be raised, not lowered: a weaker majority is not evidence.")
    min_group_size: int = Field(3, ge=3, description="fill_from_dependency only: at least 3 (the default); can be "
                                "raised, not lowered.")
    min_similarity_to_majority: float | None = Field(None, ge=0.0, le=1.0, description="fill_from_dependency only: change only typo-like values")
    ignore_values: list[str] = Field(default_factory=list, description="fill_from_dependency only: exact values (not substrings) "
                                     "that never count as evidence (placeholders, known-bad values). Rows with them in lhs are skipped; "
                                     "a cell holding one in `column` CAN receive the group majority (use where/row_ids to exclude it).")
    value: str | None = Field(None, description="set_value only")

    @model_validator(mode="after")
    def _check(self):
        need = {"map_values": "mapping", "transform": "transforms", "fill_from_dependency": "lhs", "set_value": "value"}[self.kind]
        if getattr(self, need) is None:
            raise ValueError(f"kind '{self.kind}' requires '{need}'")
        if self.kind == "fill_from_dependency" and self.column in self.lhs:
            raise ValueError("column cannot be part of lhs")
        if self.kind == "set_value" and not self.where and not self.row_ids:
            raise ValueError("set_value requires 'where' or 'row_ids' (refusing to overwrite a whole column)")
        return self


class Postcondition(BaseModel):
    kind: Literal["dependency_holds", "matches_regex", "values_absent"] = Field(
        description="dependency_holds: lhs->rhs (needs lhs, rhs). matches_regex: column fully matches regex. "
        "values_absent: none of values remain in column.")
    column: str | None = None
    lhs: list[str] | None = None
    rhs: str | None = None
    regex: str | None = None
    values: list[str] | None = None
    ignore_values: list[str] = Field(default_factory=list, description="exact values (not substrings) exempt from the check")
    scope: Literal["affected_rows", "all_rows"] = "affected_rows"
    max_violations: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _check(self):
        if self.kind == "dependency_holds" and (not self.lhs or not self.rhs):
            raise ValueError("dependency_holds needs lhs and rhs")
        if self.kind == "matches_regex" and (not self.column or not self.regex):
            raise ValueError("matches_regex needs column and regex")
        if self.kind == "values_absent" and (not self.column or not self.values):
            raise ValueError("values_absent needs column and values")
        return self

    def target_column(self) -> str:
        return self.rhs if self.kind == "dependency_holds" else self.column


class RepairPlan(BaseModel):
    hypothesis_id: str
    rationale: str = Field(description="evidence justifying the repair")
    operations: list[RepairOperation] = Field(min_length=1, max_length=20)
    postconditions: list[Postcondition] = Field(min_length=1, description="checks that must hold after the repair; must cover every repaired column")

    @model_validator(mode="after")
    def _check(self):
        covered = {p.target_column() for p in self.postconditions}
        missing = {op.column for op in self.operations} - covered
        if missing:
            raise ValueError(f"No postcondition covers repaired column(s) {sorted(missing)}")
        return self


# ---------------------------------------------------------------- computing changes
def _apply_transforms(s: pd.Series, transforms: list[Transform]) -> pd.Series:
    for t in transforms:
        if t.op == "strip":
            s = s.str.strip()
        elif t.op == "lower":
            s = s.str.lower()
        elif t.op == "upper":
            s = s.str.upper()
        elif t.op == "title":
            s = s.str.title()
        elif t.op == "collapse_whitespace":
            s = s.str.replace(r"\s+", " ", regex=True)
        elif t.op == "remove_chars":
            s = s.str.replace(f"[{re.escape(t.chars)}]", "", regex=True)
        elif t.op == "regex_replace":
            s = s.str.replace(t.pattern, t.replacement, regex=True)
    return s


def _dependency_majority(work: pd.DataFrame, op: RepairOperation, mask: pd.Series) -> pd.Series:
    """New values for rows whose `column` disagrees with a clear majority of their lhs-group.

    Evidence (the majority) is computed from ALL rows whose lhs and column hold no ignored
    value. Ignored values never vote, but a cell holding one in `column` (a placeholder, a
    known-bad value) can still receive the majority. Only rows in `mask` change.
    """
    lhs, col = op.lhs, op.column
    lhs_ok = ~work[lhs].isin(op.ignore_values).any(axis=1)
    voters = work.loc[lhs_ok & ~work[col].isin(op.ignore_values), lhs + [col]]
    cnt = voters.groupby(lhs + [col], sort=False).size().rename("n").reset_index()
    cnt["total"] = cnt.groupby(lhs)["n"].transform("sum")
    cnt["max_n"] = cnt.groupby(lhs)["n"].transform("max")
    cnt["is_top"] = cnt["n"] == cnt["max_n"]
    cnt["n_top"] = cnt.groupby(lhs)["is_top"].transform("sum")
    winners = cnt[cnt["is_top"] & (cnt["n_top"] == 1) & (cnt["total"] >= op.min_group_size)
                  & (cnt["n"] / cnt["total"] >= op.min_majority_share)]
    winners = winners[lhs + [col]].rename(columns={col: "__majority"})
    candidates = work.loc[lhs_ok, lhs + [col]]
    merged = candidates.reset_index().merge(winners, on=lhs, how="inner").set_index("row_id")
    target = merged[(merged[col] != merged["__majority"]) & merged.index.isin(mask.index[mask])]
    if op.min_similarity_to_majority is not None:
        # the similarity filter targets typos; ignored values (placeholders) are exempt
        keep = [o in op.ignore_values or string_similarity(o, m) >= op.min_similarity_to_majority
                for o, m in zip(target[col], target["__majority"])]
        target = target[keep]
    return target["__majority"]


def compute_changes(df: pd.DataFrame, plan: RepairPlan) -> pd.DataFrame:
    """Run the plan on a copy and return the cell-level diff (row_id, column, old, new)."""
    work = df.copy()
    for op in plan.operations:
        require_columns(work, [op.column] + (op.lhs or []))
        mask = build_mask(work, op.where, op.row_ids)
        col = op.column
        if op.kind == "map_values":
            target = mask & work[col].isin(list(op.mapping))
            work.loc[target, col] = work.loc[target, col].map(op.mapping)
        elif op.kind == "set_value":
            work.loc[mask, col] = op.value
        elif op.kind == "transform":
            work.loc[mask, col] = _apply_transforms(work.loc[mask, col], op.transforms)
        elif op.kind == "fill_from_dependency":
            new = _dependency_majority(work, op, mask)
            work.loc[new.index, col] = new
    changed = (work != df).stack()
    changed = changed[changed]
    rows = [(r, c, df.at[r, c], work.at[r, c]) for r, c in changed.index]
    return pd.DataFrame(rows, columns=["row_id", "column", "old", "new"])


# ---------------------------------------------------------------- preview_repair
class PreviewRepairArgs(BaseModel):
    plan: RepairPlan


def _plan_signature(plan: RepairPlan) -> str:
    return json.dumps(plan.model_dump(exclude={"rationale", "hypothesis_id"}), sort_keys=True, default=str)


def _ambiguous_mappings(df: pd.DataFrame, plan: RepairPlan, changes: pd.DataFrame, max_notes: int = 8) -> list[str]:
    """map_values entries whose target is no closer to the old value than other plausible values.

    A plausible rival is a value of the column that recurs (>= 2 rows, and >= 20% as frequent as
    the chosen target) and is at least as similar to the old value as the target is: string
    similarity alone then cannot say which one was meant."""
    notes = []
    for op in plan.operations:
        if op.kind != "map_values" or not op.mapping:
            continue
        counts = df[op.column].value_counts()
        used = set(changes.loc[changes["column"] == op.column, "old"]) if not changes.empty else set()
        for old, new in [(o, n) for o, n in op.mapping.items() if o in used and o != n][:100]:
            floor = max(2, 0.2 * counts.get(new, 0))
            matcher = SequenceMatcher(None, "", old)      # seq2 (old) is analysed once
            matcher.set_seq1(new)
            target = matcher.ratio()
            rivals = []
            for value, n in counts.head(2000).items():
                if n < floor or value == new or value in op.mapping:
                    continue
                matcher.set_seq1(value)
                if matcher.real_quick_ratio() >= target and matcher.quick_ratio() >= target and matcher.ratio() >= target:
                    rivals.append(value)
                    if len(rivals) == 3:
                        break
            if rivals:
                notes.append(f"'{old}' -> '{new}' in {op.column} is ambiguous: {rivals} are at least as similar to "
                             f"'{old}'. String similarity alone cannot decide; use evidence from other columns "
                             f"(e.g. fill_from_dependency) or flag_for_human.")
    if len(notes) > max_notes:
        notes = notes[:max_notes] + [f"... and {len(notes) - max_notes} more ambiguous mappings."]
    return notes


BLOCK_MIN_ROWS = 10        # a minority value held by >= 10 rows...
BLOCK_MIN_SHARE = 0.2      # ...and >= 20% of its group...
BLOCK_MAX_SIMILARITY = 0.5  # ...that looks nothing like the majority is a "large dissimilar block"


def _large_dissimilar_blocks(df: pd.DataFrame, plan: RepairPlan, changes: pd.DataFrame) -> list[str]:
    """fill_from_dependency changes that overwrite large blocks of values unlike the majority.

    Random errors are rare and scattered; a big block of a completely different value in a
    group usually means the group legitimately has two values (the dependency is not real)."""
    notes = []
    for op in plan.operations:
        if op.kind != "fill_from_dependency" or changes.empty:
            continue
        # placeholders (declared ignore_values, empty cells) being filled are not "blocks of values"
        ch = changes[(changes["column"] == op.column) & ~changes["old"].isin(set(op.ignore_values) | {""})]
        if ch.empty:
            continue
        lhs, col = op.lhs, op.column
        sizes = df.groupby(lhs).size().rename("group_size").reset_index()
        counts = df.groupby(lhs + [col]).size().rename("block_size").reset_index()
        rows = df.loc[ch["row_id"], lhs].reset_index(drop=True)
        rows[col], rows["new"] = ch["old"].values, ch["new"].values
        rows = rows.merge(sizes, on=lhs).merge(counts, on=lhs + [col])
        big = rows[(rows["block_size"] >= BLOCK_MIN_ROWS) & (rows["block_size"] >= BLOCK_MIN_SHARE * rows["group_size"])]
        if big.empty:
            continue
        pairs = {(o, n): string_similarity(o, n) for o, n in set(zip(big[col], big["new"]))}
        big = big[[pairs[(o, n)] < BLOCK_MAX_SIMILARITY for o, n in zip(big[col], big["new"])]]
        if big.empty:
            continue
        ex = big.sort_values("block_size", ascending=False).iloc[0]
        notes.append(f"{len(big)} of the {len(ch)} cells changed in '{col}' are large blocks of values unlike their "
                     f"group's majority (e.g. '{ex[col]}' x{ex['block_size']} where the majority is '{ex['new']}'). "
                     f"Random errors are rare and scattered; a large block of a different value usually means the "
                     f"group legitimately has two values, i.e. {' + '.join(lhs)} -> {col} does not really hold. "
                     f"Find evidence in another column before applying.")
    return notes


def preview_repair(ctx, args: PreviewRepairArgs) -> dict:
    plan = args.plan
    state = ctx.agent_state
    if state is not None and plan.hypothesis_id not in state.hypotheses:
        raise ToolError(f"Unknown hypothesis '{plan.hypothesis_id}'. Record it with record_hypothesis first.")
    for pc in plan.postconditions:
        require_columns(ctx.df, [c for c in [pc.column, pc.rhs, *(pc.lhs or [])] if c])
    changes = compute_changes(ctx.df, plan)
    pid = ctx.new_id("preview_")
    ctx.previews[pid] = Preview(pid, plan, changes, ctx.data_version)

    warnings = []
    if changes.empty:
        warnings.append("This plan changes nothing.")
    for col, n in changes["column"].value_counts().items():
        if n > 0.2 * len(ctx.df):
            warnings.append(f"Changes {n} cells in '{col}' (>20% of rows). Make sure this is intended.")
    same = [o.op_id for o in ctx.operations.values()
            if o.verification and not o.verification.get("passed") and _plan_signature(o.plan) == _plan_signature(plan)]
    if same:
        warnings.append(f"This plan is identical to {same}, which failed verification. Unless the data changed, it "
                        "will fail again: change the operations or the postconditions.")
    warnings += _large_dissimilar_blocks(ctx.df, plan, changes)
    warnings += _ambiguous_mappings(ctx.df, plan, changes)
    transitions = (changes.groupby(["column", "old", "new"]).size().sort_values(ascending=False).head(25)
                   .reset_index(name="count").to_dict(orient="records")) if not changes.empty else []
    out = {   # most important keys first: long results are truncated at the end
        "preview_id": pid,
        "n_cells_changed": len(changes),
        "n_rows_affected": int(changes["row_id"].nunique()) if not changes.empty else 0,
        "changes_by_column": changes["column"].value_counts().to_dict() if not changes.empty else {},
        "warnings": warnings,
    }
    if ctx.verify_repairs and not changes.empty:
        from tools.verify import predict_verification
        out["predicted_verification"] = predict_verification(ctx, plan, changes)
        out["next"] = ("If the transitions look right, call apply_repair with this preview_id."
                       if out["predicted_verification"]["would_pass"] else
                       "Predicted to FAIL verification: fix the plan (operations, postconditions or row filters) "
                       "and preview again, rather than applying it.")
    else:
        out["next"] = "If the transitions look right, call apply_repair with this preview_id."
    out["top_transitions"] = transitions
    out["sample_changes"] = changes.head(5).to_dict(orient="records")
    return out


# ---------------------------------------------------------------- apply_repair
class ApplyRepairArgs(BaseModel):
    preview_id: str


def apply_repair(ctx, args: ApplyRepairArgs) -> dict:
    preview = ctx.previews.get(args.preview_id)
    if preview is None:
        raise ToolError(f"Unknown preview '{args.preview_id}'.")
    if preview.data_version != ctx.data_version:
        raise ToolError("The data changed since this preview was computed. Preview the plan again.")
    ch = preview.changes
    if ch.empty:
        raise ToolError("This preview has no changes to apply.")
    for col, grp in ch.groupby("column"):
        current = ctx.df.loc[grp["row_id"], col].values
        assert (current == grp["old"].values).all(), "data drifted from preview"
        ctx.df.loc[grp["row_id"], col] = grp["new"].values
    ctx.data_version += 1
    op_id = ctx.new_id("op_")
    ctx.operations[op_id] = Operation(op_id, preview.plan, ch)
    del ctx.previews[args.preview_id]
    if not ctx.verify_repairs:
        return {"op_id": op_id, "n_cells_changed": len(ch), "status": "applied_unverified"}
    # verification is automatic: computed by Python, so it cannot be skipped or forgotten
    from tools.verify import reverify_failed, run_verification
    verification = run_verification(ctx, op_id)
    out = {"op_id": op_id, "n_cells_changed": len(ch), "status": ctx.operations[op_id].status}
    rechecked = reverify_failed(ctx, exclude=op_id)   # a corrective repair may have fixed an earlier failure
    if rechecked:
        out["earlier_failed_repairs_rechecked"] = rechecked
    out["verification"] = verification
    return out


# ---------------------------------------------------------------- rollback_repair
class RollbackRepairArgs(BaseModel):
    op_id: str


def rollback_repair(ctx, args: RollbackRepairArgs) -> dict:
    op = ctx.operations.get(args.op_id)
    if op is None:
        raise ToolError(f"Unknown operation '{args.op_id}'.")
    if op.status == "rolled_back":
        raise ToolError("Operation already rolled back.")
    ch = op.changes
    for col, grp in ch.groupby("column"):
        current = ctx.df.loc[grp["row_id"], col].values
        if not (current == grp["new"].values).all():
            raise ToolError("Some cells were modified by a later operation. Roll back later operations first.")
    for col, grp in ch.groupby("column"):
        ctx.df.loc[grp["row_id"], col] = grp["old"].values
    op.status = "rolled_back"
    ctx.data_version += 1
    return {"op_id": args.op_id, "status": "rolled_back", "n_cells_restored": len(ch)}


# ---------------------------------------------------------------- end-of-session safety net
def rollback_unverified(ctx) -> list[dict]:
    """Undo every operation that is not verified (newest first). Called by the harness
    when a session ends, so unverified changes never reach the output."""
    undone = []
    for op in reversed(list(ctx.operations.values())):
        if op.status in ("applied_unverified", "verification_failed"):
            try:
                res = rollback_repair(ctx, RollbackRepairArgs(op_id=op.op_id))
                undone.append({"op_id": op.op_id, "hypothesis_id": op.plan.hypothesis_id, "n_cells_restored": res["n_cells_restored"]})
            except ToolError as e:
                undone.append({"op_id": op.op_id, "error": str(e)})
    return undone
