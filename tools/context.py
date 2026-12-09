"""Execution context: everything tools operate on.

- df:        the working copy that repairs modify
- original:  the untouched dirty data (for diffs, verification, rollback)
- previews:  computed-but-not-applied repairs
- operations: the repair log (who changed which cell, from what, to what, why)

`data_version` increases on every modification so that a preview computed on an
older state of the data cannot be applied by mistake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Preview:
    preview_id: str
    plan: Any                 # RepairPlan
    changes: pd.DataFrame     # columns: row_id, column, old, new
    data_version: int


@dataclass
class Operation:
    op_id: str
    plan: Any
    changes: pd.DataFrame
    status: str = "applied_unverified"   # -> verified | verification_failed | rolled_back
    verification: dict | None = None


@dataclass
class ToolContext:
    df: pd.DataFrame
    original: pd.DataFrame
    previews: dict[str, Preview] = field(default_factory=dict)
    operations: dict[str, Operation] = field(default_factory=dict)
    data_version: int = 0
    agent_state: Any = None   # set by the agent; None when tools are used by a script
    verify_repairs: bool = True   # preview predicts / apply runs verification (the fixed baseline turns it off)
    cache: dict = field(default_factory=dict)   # per-session computations, e.g. reference dependencies
    _counter: int = 0

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "ToolContext":
        return cls(df=df.copy(), original=df.copy())

    def new_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"

    def active_operations(self) -> list[Operation]:
        return [op for op in self.operations.values() if op.status != "rolled_back"]
