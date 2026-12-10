"""Builds the tool registry the agent sees."""
from __future__ import annotations

from tools.registry import ToolDefinition, ToolRegistry


def build_registry(include_agent_tools: bool = True) -> ToolRegistry:
    from tools import dependencies, explore, profiling, repair, similarity, verify

    reg = ToolRegistry()
    T = ToolDefinition
    # --- read-only investigation
    reg.register(T("profile_dataset", "Overview of all columns: distinct counts, dominant values, numeric share, "
                   "values recurring across columns (possible missing-value placeholders), random sample rows.",
                   profiling.ProfileDatasetArgs, profiling.profile_dataset))
    reg.register(T("profile_column", "Profile up to 6 columns in one call: top and singleton values, value shapes "
                   "(format patterns), lengths, numeric summary, whitespace and case variants.",
                   profiling.ProfileColumnArgs, profiling.profile_column))
    reg.register(T("get_distinct_values", "Distinct values of a column with counts, paginated; can sort ascending "
                   "to find rare values or filter by regex.", explore.GetDistinctValuesArgs, explore.get_distinct_values))
    reg.register(T("query_rows", "Retrieve rows matching structured filters (paginated) to inspect records in context.",
                   explore.QueryRowsArgs, explore.query_rows))
    reg.register(T("group_summary", "Summarise a column inside every group of other column(s) in ONE call: group "
                   "sizes, number of distinct values, and the top values or formats per group (e.g. which states use "
                   "which zip format). Use it instead of querying groups one by one.",
                   explore.GroupSummaryArgs, explore.group_summary))
    reg.register(T("find_dependencies", "Discover (approximate) functional dependencies A -> B over the whole table: "
                   "column(s) A whose value determines B in most rows. Broken dependencies point to errors.",
                   dependencies.FindDependenciesArgs, dependencies.find_dependencies))
    reg.register(T("check_dependency", "Inspect lhs -> rhs for up to 6 rhs columns in one call: per rhs, the groups "
                   "where it disagrees, majority vs minority values, their similarity, and example row ids.",
                   dependencies.CheckDependencyArgs, dependencies.check_dependency))
    reg.register(T("find_similar_values", "Find values in a column that may denote the same thing: identical after "
                   "normalization, or fuzzy (edit-similar). Optional context columns help tell look-alikes apart.",
                   similarity.FindSimilarValuesArgs, similarity.find_similar_values))
    # --- controlled modification
    reg.register(T("preview_repair", "Compute (without applying) the cell changes a RepairPlan would make, and predict "
                   "whether verification would pass. Requires a recorded hypothesis and postconditions covering "
                   "every repaired column.",
                   repair.PreviewRepairArgs, repair.preview_repair, mutating=True))
    reg.register(T("apply_repair", "Apply a previewed repair and verify it automatically: changes present, no "
                   "unexplained changes, your postconditions before vs after, and an independent check that strong "
                   "relationships in the data did not get clearly worse. Earlier repairs that failed verification "
                   "are re-checked. Rejected if the data changed since the preview.",
                   repair.ApplyRepairArgs, repair.apply_repair, mutating=True))
    reg.register(T("rollback_repair", "Undo an applied repair, restoring original values.",
                   repair.RollbackRepairArgs, repair.rollback_repair, mutating=True))
    reg.register(T("verify_repair", "Verify an applied repair again, e.g. after a corrective repair (apply_repair "
                   "already verifies once). If it passes, the repair's hypothesis is marked 'repaired' automatically.",
                   verify.VerifyRepairArgs, verify.verify_repair, mutating=True))
    if include_agent_tools:
        from agent import meta_tools as M
        reg.register(T("record_hypothesis", "Record a suspicion about the data with the evidence that motivated it. "
                       "Returns an id that repairs must reference.", M.RecordHypothesisArgs, M.record_hypothesis))
        reg.register(T("update_hypothesis", "Update a hypothesis status (supported/rejected/repaired/unresolved) with new evidence.",
                       M.UpdateHypothesisArgs, M.update_hypothesis))
        reg.register(T("flag_for_human", "Report an issue you cannot resolve safely, with the reason. Select the "
                       "affected rows with filters (e.g. Score matches a regex) or row ids; no need to look them up first.",
                       M.FlagForHumanArgs, M.flag_for_human))
        reg.register(T("get_notebook", "Show your hypotheses, flags and repair log.", M.GetNotebookArgs, M.get_notebook))
        reg.register(T("finish", "End the session with a summary. Refused while repairs are unverified or hypotheses open.",
                       M.FinishArgs, M.finish))
    return reg
