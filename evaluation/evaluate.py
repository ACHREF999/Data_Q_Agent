"""Cell-level evaluation against ground truth.

Used ONLY after a cleaning run has finished. The agent never imports this module
and never sees the ground-truth files.

Definitions (E = cells where dirty != clean, i.e. true errors;
             C = cells the method changed, repaired != dirty):
  detection precision = |C ∩ E| / |C|      detection recall = |C ∩ E| / |E|
  repair precision    = correct / |C|      repair recall    = correct / |E|
      where correct = changed cells whose new value equals the clean value
  false repair rate   = |C \\ E| / |C|      (correct cells that were damaged)
  preservation        = 1 - |C \\ E| / |not E|
  remaining errors    = cells where repaired != clean
Flagged cells (handed to a human) are reported separately as abstention.
"""
from __future__ import annotations

import pandas as pd


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def _f1(p: float | None, r: float | None) -> float | None:
    return round(2 * p * r / (p + r), 4) if p and r else 0.0


def evaluate(dirty: pd.DataFrame, repaired: pd.DataFrame, clean: pd.DataFrame,
             flagged_cells: set[tuple[str, str]] | None = None) -> dict:
    assert list(dirty.columns) == list(clean.columns) == list(repaired.columns), "column mismatch"
    assert dirty.index.equals(clean.index) and dirty.index.equals(repaired.index), "row mismatch"

    E = dirty != clean
    C = repaired != dirty
    correct = C & (repaired == clean)

    def block(e, c, ok) -> dict:
        nE, nC, nCE, nOK = int(e.values.sum()), int(c.values.sum()), int((c & e).values.sum()), int(ok.values.sum())
        dp, dr = _ratio(nCE, nC), _ratio(nCE, nE)
        rp, rr = _ratio(nOK, nC), _ratio(nOK, nE)
        n_correct_cells = int((~e).values.sum())
        damaged = int((c & ~e).values.sum())
        return {
            "error_cells": nE, "changed_cells": nC, "correct_repairs": nOK,
            "detection_precision": dp, "detection_recall": dr, "detection_f1": _f1(dp, dr),
            "repair_precision": rp, "repair_recall": rr, "repair_f1": _f1(rp, rr),
            "false_repair_rate": _ratio(damaged, nC), "damaged_correct_cells": damaged,
            "preservation": round(1 - damaged / n_correct_cells, 6) if n_correct_cells else None,
        }

    result = block(E, C, correct)
    result["remaining_errors"] = int((repaired != clean).values.sum())
    result["per_column"] = {col: block(E[[col]], C[[col]], correct[[col]]) for col in dirty.columns if E[col].any() or C[col].any()}

    if flagged_cells:
        flags = pd.DataFrame(False, index=dirty.index, columns=dirty.columns)
        for r, c in flagged_cells:
            if r in flags.index and c in flags.columns:
                flags.at[r, c] = True
        nF = int(flags.values.sum())
        result["abstention"] = {
            "flagged_cells": nF,
            "flagged_cells_that_are_errors": int((flags & E).values.sum()),
            "flag_precision": _ratio(int((flags & E).values.sum()), nF),
            "errors_covered_by_flags_or_changes": _ratio(int(((flags | C) & E).values.sum()), int(E.values.sum())),
        }
    return result
