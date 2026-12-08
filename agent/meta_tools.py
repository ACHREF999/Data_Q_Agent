"""Tools through which the agent manages its own reasoning state."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from agent.state import HumanFlag, Hypothesis
from tools.common import ToolError


class RecordHypothesisArgs(BaseModel):
    statement: str = Field(description="What you suspect, stated so it can be confirmed or refuted.")
    columns: list[str]
    evidence: str = Field(description="The observation that motivated this hypothesis.")


def record_hypothesis(ctx, args: RecordHypothesisArgs) -> dict:
    state = ctx.agent_state
    hid = f"H{len(state.hypotheses) + 1}"
    state.hypotheses[hid] = Hypothesis(hid, args.statement, args.columns, evidence=[args.evidence])
    return {"hypothesis_id": hid, "status": "open"}


class UpdateHypothesisArgs(BaseModel):
    hypothesis_id: str
    status: Literal["open", "supported", "rejected", "repaired", "unresolved"]
    evidence: str = Field(description="New evidence justifying the status.")


def update_hypothesis(ctx, args: UpdateHypothesisArgs) -> dict:
    state = ctx.agent_state
    h = state.hypotheses.get(args.hypothesis_id)
    if h is None:
        raise ToolError(f"Unknown hypothesis '{args.hypothesis_id}'.")
    if args.status == "repaired":
        verified = [o for o in ctx.operations.values() if o.plan.hypothesis_id == h.id and o.status == "verified"]
        if not verified:
            raise ToolError("A hypothesis can only be marked 'repaired' after a repair for it passed verify_repair.")
    h.status = args.status
    h.evidence.append(args.evidence)
    return {"hypothesis_id": h.id, "status": h.status}


class FlagForHumanArgs(BaseModel):
    description: str = Field(description="What the issue is.")
    columns: list[str]
    row_ids: list[str] = Field(default_factory=list, max_length=200, description="Affected rows (if known).")
    reason: str = Field(description="Why it cannot be repaired automatically.")
    hypothesis_id: str | None = None


def flag_for_human(ctx, args: FlagForHumanArgs) -> dict:
    state = ctx.agent_state
    fid = f"F{len(state.flags) + 1}"
    state.flags.append(HumanFlag(fid, args.description, args.columns, [str(r) for r in args.row_ids], args.reason, args.hypothesis_id))
    return {"flag_id": fid}


class GetNotebookArgs(BaseModel):
    pass


def get_notebook(ctx, args: GetNotebookArgs) -> dict:
    """Your hypotheses, flags and repair log -- useful after old tool outputs were trimmed."""
    state = ctx.agent_state
    ops = [{"op_id": o.op_id, "hypothesis_id": o.plan.hypothesis_id, "status": o.status,
            "n_cells": len(o.changes), "columns": sorted(o.changes["column"].unique().tolist())}
           for o in ctx.operations.values()]
    return {**state.to_dict(), "operations": ops}


class FinishArgs(BaseModel):
    summary: str = Field(description="Findings, repairs made, issues left unresolved, and remaining doubts.")


def finish(ctx, args: FinishArgs) -> dict:
    state = ctx.agent_state
    pending = [o.op_id for o in ctx.operations.values() if o.status in ("applied_unverified", "verification_failed")]
    if pending:
        raise ToolError(f"Cannot finish: operations {pending} are unverified or failed verification. Verify or roll them back.")
    still_open = [h.id for h in state.hypotheses.values() if h.status == "open"]
    if still_open:
        raise ToolError(f"Cannot finish: hypotheses {still_open} are still open. Mark each supported/rejected/repaired/unresolved.")
    state.finished = True
    state.final_summary = args.summary
    return {"finished": True}
