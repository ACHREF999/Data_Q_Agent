"""Checks the verification layer on repairs taken from real agent runs (no LLM needed).

    python -m tests.test_verification

Ground truth is never used here: each case asserts what the harness must SAY
about a repair (verified, failed, warned), computed from the dirty data alone.
"""
import json

from agent.state import AgentState
from tools import build_registry
from tools.context import ToolContext
from tools.data import load_table

REG = build_registry()


def session(dataset: str):
    ctx = ToolContext.from_dataframe(load_table(f"data/dirty/{dataset}.csv", "index"))
    ctx.agent_state = AgentState()
    h = REG.call("record_hypothesis", ctx, statement="s", columns=["x"], evidence="e")["hypothesis_id"]
    return ctx, h


def plan(h, operations, postconditions):
    return {"hypothesis_id": h, "rationale": "test", "operations": operations, "postconditions": postconditions}


def fill(column, lhs, **kw):
    return {"kind": "fill_from_dependency", "column": column, "lhs": lhs, **kw}


def holds(lhs, rhs, **kw):
    return {"kind": "dependency_holds", "lhs": lhs, "rhs": rhs, **kw}


def test_collateral_blocks_wrong_dependency():
    # Real run: Stateavg filled from Condition+MeasureCode damaged 20 correct cells, yet passed the
    # agent's own postcondition. Stateavg actually depends on State: the repair breaks Stateavg -> State.
    ctx, h = session("hospital")
    p = REG.call("preview_repair", ctx, plan=plan(h, [fill("Stateavg", ["Condition", "MeasureCode"])],
                                                  [holds(["Condition", "MeasureCode"], "Stateavg")]))
    pred = p["predicted_verification"]
    assert not pred["would_pass"], pred
    assert any(c["relationship"] == "Stateavg -> State" for c in pred["failing_collateral_check"]), pred
    a = REG.call("apply_repair", ctx, preview_id=p["preview_id"])
    assert a["status"] == "verification_failed"
    print("ok  collateral check blocks the wrong Stateavg repair (Stateavg -> State got worse)")


def test_corrective_repair_rechecks_earlier_failure():
    # Real run: a 10-column repair failed only because two 2-row groups had no majority; the agent fixed
    # them with a second repair but never re-verified the first, so 299 correct cells were rolled back.
    ctx, h = session("hospital")
    cols = ["HospitalName", "State", "City", "ZipCode", "PhoneNumber", "CountyName", "HospitalType",
            "HospitalOwner", "EmergencyService", "Address1"]
    a1 = REG.call("apply_repair", ctx, preview_id=REG.call("preview_repair", ctx, plan=plan(
        h, [fill(c, ["ProviderNumber"]) for c in cols], [holds(["ProviderNumber"], c, scope="all_rows") for c in cols]
    ))["preview_id"])
    assert a1["status"] == "verification_failed", a1["status"]
    assert all(c["passed"] for c in a1["verification"]["collateral_check"] if isinstance(c, dict)), "no collateral damage expected"
    h2 = REG.call("record_hypothesis", ctx, statement="s", columns=["x"], evidence="e")["hypothesis_id"]
    a2 = REG.call("apply_repair", ctx, preview_id=REG.call("preview_repair", ctx, plan=plan(
        h2, [{"kind": "map_values", "column": "HospitalType", "mapping": {"acuxe care hospixals": "acute care hospitals"}},
             {"kind": "map_values", "column": "Address1", "mapping": {"poxboxx287": "po box 287"}}],
        [holds(["ProviderNumber"], "HospitalType", scope="all_rows"), holds(["ProviderNumber"], "Address1", scope="all_rows")]
    ))["preview_id"])
    assert a2["status"] == "verified", a2
    assert a2["earlier_failed_repairs_rechecked"] == [{"op_id": a1["op_id"], "passed": True}], a2
    assert ctx.operations[a1["op_id"]].status == "verified"
    print("ok  corrective repair re-checks the earlier failed repair, which now passes (299 cells kept)")


def test_good_repairs_pass_collateral():
    cases = [
        ("hospital", [fill("ProviderNumber", ["HospitalName"])], [holds(["HospitalName"], "ProviderNumber")]),
        ("soccer", [fill("season", ["manager", "team"])], [holds(["manager", "team"], "season")]),
        ("tax", [fill("state", ["areacode"])], [holds(["areacode"], "state")]),
        ("flights", [fill(c, ["flight"], ignore_values=["empty"]) for c in ["sched_dep_time", "act_dep_time"]],
         [holds(["flight"], c, max_violations=1000) for c in ["sched_dep_time", "act_dep_time"]]),
    ]
    for dataset, ops, pcs in cases:
        ctx, h = session(dataset)
        pred = REG.call("preview_repair", ctx, plan=plan(h, ops, pcs))["predicted_verification"]
        assert "failing_collateral_check" not in pred, (dataset, pred)
        print(f"ok  correct repair on {dataset} passes the collateral check")


def test_ambiguous_mapping_warning():
    ctx, h = session("hospital")
    p = REG.call("preview_repair", ctx, plan=plan(
        h, [{"kind": "map_values", "column": "MeasureCode", "mapping": {"pn-x": "pn-2"}},
            {"kind": "map_values", "column": "Condition", "mapping": {"heart attaxk": "heart attack"}}],
        [{"kind": "values_absent", "column": "MeasureCode", "values": ["pn-x"]},
         {"kind": "values_absent", "column": "Condition", "values": ["heart attaxk"]}]))
    notes = [w for w in p["warnings"] if "ambiguous" in w]
    assert len(notes) == 1 and "'pn-x'" in notes[0], p["warnings"]
    print("ok  'pn-x' -> 'pn-2' is flagged as ambiguous; 'heart attaxk' -> 'heart attack' is not")


def test_identical_failed_plan_warning():
    ctx, h = session("hospital")
    bad = plan(h, [{"kind": "set_value", "column": "State", "row_ids": ["1"], "value": "zz"}],
               [{"kind": "values_absent", "column": "State", "values": ["zz"]}])
    a = REG.call("apply_repair", ctx, preview_id=REG.call("preview_repair", ctx, plan=bad)["preview_id"])
    REG.call("rollback_repair", ctx, op_id=a["op_id"])
    p = REG.call("preview_repair", ctx, plan=bad)
    assert any("identical" in w for w in p["warnings"]), p["warnings"]
    print("ok  repeating a plan that already failed is flagged")


def regex_fix(column, pattern, replacement):
    return {"kind": "transform", "column": column,
            "transforms": [{"op": "regex_replace", "pattern": pattern, "replacement": replacement}]}


def test_format_check_blocks_standardizing_a_convention():
    # Real run: the agent padded every 4-digit zip code to 5 digits ("US zips have 5 digits"). The data's
    # convention is 4 digits for those rows (15% of the column): 1,514 correct cells damaged.
    ctx, h = session("tax")
    p = REG.call("preview_repair", ctx, plan=plan(h, [regex_fix("zip", r"^(\d{4})$", r"0\1")],
                                                  [{"kind": "matches_regex", "column": "zip", "regex": r"\d{5}"}]))
    pred = p["predicted_verification"]
    assert not pred["would_pass"] and pred["failing_format_check"][0]["format"] == "9999", pred
    assert REG.call("apply_repair", ctx, preview_id=p["preview_id"])["status"] == "verification_failed"
    print("ok  format check blocks rewriting a common format (4-digit zips)")


def test_format_check_allows_rare_variants():
    # Doubled quotes in names (Jun''ichi) are a rare variant: fixing them must not trip the format check.
    ctx, h = session("tax")
    p = REG.call("preview_repair", ctx, plan=plan(
        h, [regex_fix("fname", "''", "'"), regex_fix("lname", "''", "'")],
        [{"kind": "values_absent", "column": c, "values": ["x"]} for c in ("fname", "lname")]))
    assert p["n_cells_changed"] > 20 and "failing_format_check" not in p["predicted_verification"], p
    print(f"ok  format check allows fixing a rare variant ({p['n_cells_changed']} cells)")


def test_majority_threshold_cannot_be_lowered():
    ctx, h = session("soccer")
    res = REG.execute("preview_repair", {"plan": plan(h, [fill("city", ["team", "season"], min_majority_share=0.5)],
                                                      [holds(["team", "season"], "city")])}, ctx)
    assert "error" in res and "0.6" in json.dumps(res), res
    print("ok  min_majority_share below the 0.6 default is refused")


def test_large_dissimilar_block_warning():
    # Real run: city/stadium/manager filled from team+season overwrote large blocks of legitimate values.
    ctx, h = session("soccer")
    p = REG.call("preview_repair", ctx, plan=plan(h, [fill("stadium", ["team", "season"])],
                                                  [holds(["team", "season"], "stadium", max_violations=100)]))
    assert any("large blocks" in w for w in p["warnings"]), p["warnings"]
    ctx, h = session("hospital")   # typo repairs: small, similar minorities -> no such warning
    p = REG.call("preview_repair", ctx, plan=plan(h, [fill("City", ["ProviderNumber"])],
                                                  [holds(["ProviderNumber"], "City", max_violations=5)]))
    assert not any("large blocks" in w for w in p["warnings"]), p["warnings"]
    print("ok  large blocks of dissimilar values are warned about; typo repairs are not")


def test_group_summary_and_flag_filters():
    ctx, h = session("tax")
    g = REG.call("group_summary", ctx, group_by=["state"], column="zip", summarize="shapes",
                 conditions=[{"column": "zip", "op": "regex", "value": r"^\d{4}$"}], limit=60)
    states = {x["group"]["state"] for x in g["groups"]}
    assert {"MA", "CT"} <= states and g["rows_matched"] == 1530, g
    ctx, h = session("hospital")
    f = REG.call("flag_for_human", ctx, description="d", columns=["Score"], reason="r",
                 conditions=[{"column": "Score", "op": "regex", "value": "x"}])
    assert f["n_rows_flagged"] == 23 and len(ctx.agent_state.flags[0].row_ids) == 23, f
    print(f"ok  group_summary answers a per-group question in one call ({len(states)} states); "
          "flag_for_human selects rows by filter")


def main():
    test_collateral_blocks_wrong_dependency()
    test_corrective_repair_rechecks_earlier_failure()
    test_good_repairs_pass_collateral()
    test_ambiguous_mapping_warning()
    test_identical_failed_plan_warning()
    test_format_check_blocks_standardizing_a_convention()
    test_format_check_allows_rare_variants()
    test_majority_threshold_cannot_be_lowered()
    test_large_dissimilar_block_warning()
    test_group_summary_and_flag_filters()
    print("verification checks OK")


if __name__ == "__main__":
    main()
