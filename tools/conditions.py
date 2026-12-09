"""Structured row filters.

The LLM never writes pandas code. It describes *which rows* it means with a list
of RowConditions (combined with AND), and Python turns that into a boolean mask.
"""
from __future__ import annotations

import re
import warnings
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from tools.common import ToolError, require_columns


ROW_ID = "row_id"   # the row identifier is the index, but the agent may name it like a column


class RowCondition(BaseModel):
    """One filter on one column. Several conditions are combined with AND."""

    column: str = Field(description="a column name, or 'row_id'")
    op: Literal["eq", "ne", "in", "not_in", "contains", "regex", "not_regex"] = Field(
        description="in/not_in take a list; regex is searched anywhere (anchor with ^$)"
    )
    value: str | list[str]


def build_mask(df: pd.DataFrame, conditions: list[RowCondition], row_ids: list[str] | None = None) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    require_columns(df, [c.column for c in conditions if c.column != ROW_ID])
    for cond in conditions:
        s = pd.Series(df.index, index=df.index) if cond.column == ROW_ID else df[cond.column]
        v = cond.value
        if cond.op in ("in", "not_in"):
            values = v if isinstance(v, list) else [v]
            m = s.isin(values)
            m = ~m if cond.op == "not_in" else m
        else:
            if isinstance(v, list):
                raise ToolError(f"Operator '{cond.op}' expects a single string value, got a list.")
            if cond.op == "eq":
                m = s == v
            elif cond.op == "ne":
                m = s != v
            elif cond.op == "contains":
                m = s.str.contains(v, regex=False)
            else:
                try:
                    re.compile(v)
                except re.error as e:
                    raise ToolError(f"Invalid regex {v!r}: {e}")
                with warnings.catch_warnings():   # pandas warns about capture groups; harmless here
                    warnings.simplefilter("ignore", UserWarning)
                    m = s.str.contains(v, regex=True)
                m = ~m if cond.op == "not_regex" else m
        mask &= m
    if row_ids is not None:
        mask &= df.index.isin([str(r) for r in row_ids])
    return mask
