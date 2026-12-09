"""Evidence retrieval (read-only): distinct values and row queries."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from tools.common import ToolError, paginate, require_columns
from tools.conditions import RowCondition, build_mask


# ---------------------------------------------------------------- get_distinct_values
class GetDistinctValuesArgs(BaseModel):
    column: str
    order: Literal["frequency_desc", "frequency_asc", "alphabetical"] = Field(
        "frequency_desc", description="frequency_asc is useful to find rare (often erroneous) values.")
    value_regex: str | None = Field(None, description="Optional: only values matching this regex (searched anywhere).")
    offset: int = Field(0, ge=0)
    limit: int = Field(50, ge=1, le=200)


def get_distinct_values(ctx, args: GetDistinctValuesArgs) -> dict:
    require_columns(ctx.df, [args.column])
    vc = ctx.df[args.column].value_counts()
    if args.value_regex:
        try:
            re.compile(args.value_regex)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}")
        vc = vc[vc.index.str.contains(args.value_regex, regex=True)]
    if args.order == "frequency_asc":
        vc = vc.sort_values(kind="stable")
    elif args.order == "alphabetical":
        vc = vc.sort_index()
    items = [{"value": v, "count": int(n)} for v, n in vc.items()]
    return {"column": args.column, **paginate(items, args.offset, args.limit)}


# ---------------------------------------------------------------- query_rows
class QueryRowsArgs(BaseModel):
    conditions: list[RowCondition] = Field(default_factory=list, description="AND-combined filters. Empty = all rows.")
    row_ids: list[str] | None = Field(None, description="Optional: restrict to these row ids.")
    columns: list[str] | None = Field(None, description="Columns to return (default: all). row_id is always included.")
    offset: int = Field(0, ge=0)
    limit: int = Field(20, ge=1, le=100)


def query_rows(ctx, args: QueryRowsArgs) -> dict:
    df = ctx.df
    columns = [c for c in (args.columns or []) if c != "row_id"]
    if columns:
        require_columns(df, columns)
    mask = build_mask(df, args.conditions, args.row_ids)
    matched = df.loc[mask, columns] if columns else df.loc[mask]
    page = matched.iloc[args.offset: args.offset + args.limit].reset_index().to_dict(orient="records")
    return {
        "total_matched": int(mask.sum()),
        "offset": args.offset,
        "returned": len(page),
        "has_more": args.offset + len(page) < int(mask.sum()),
        "rows": page,
    }
