"""Human-readable report of an agent run: hypotheses, repairs with their
verification outcome, issues flagged for humans, and (if available) metrics."""
from __future__ import annotations


def write_report(ctx, metrics: dict | None, path: str) -> None:
    st = ctx.agent_state
    L = ["# Data-quality agent report", ""]
    L += ["## Agent summary", "", st.final_summary or "_The agent did not call finish (budget exhausted)._", ""]
    if st.stop_reason:
        L += [f"**Run stopped early:** {st.stop_reason}", ""]
    if st.auto_rolled_back:
        L += [f"**Unverified repairs rolled back at the end:** {st.auto_rolled_back}", ""]
    L += [f"Turns used: {st.step}", ""]

    L += ["## Hypotheses", "", "| id | status | columns | statement |", "|---|---|---|---|"]
    for h in st.hypotheses.values():
        L.append(f"| {h.id} | {h.status} | {', '.join(h.columns)} | {h.statement} |")
    L.append("")
    for h in st.hypotheses.values():
        L.append(f"**{h.id}** evidence: " + " → ".join(h.evidence))
        L.append("")

    L += ["## Repairs", "", "| op | hypothesis | status | cells | columns | rationale |", "|---|---|---|---|---|---|"]
    for o in ctx.operations.values():
        cols = ", ".join(sorted(o.changes["column"].unique()))
        L.append(f"| {o.op_id} | {o.plan.hypothesis_id} | {o.status} | {len(o.changes)} | {cols} | {o.plan.rationale} |")
    L.append("")

    L += ["## Flagged for human review", ""]
    for f in st.flags:
        L.append(f"- **{f.id}** ({', '.join(f.columns)}; {len(f.row_ids)} rows): {f.description} — _{f.reason}_")
    if not st.flags:
        L.append("_none_")
    L.append("")

    if metrics:
        keys = ["error_cells", "changed_cells", "correct_repairs", "detection_precision", "detection_recall",
                "repair_precision", "repair_recall", "repair_f1", "false_repair_rate", "preservation", "remaining_errors"]
        L += ["## Evaluation against ground truth (computed after the run)", "", "| metric | value |", "|---|---|"]
        L += [f"| {k} | {metrics.get(k)} |" for k in keys]
        if "abstention" in metrics:
            L += [f"| {k} | {v} |" for k, v in metrics["abstention"].items()]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
