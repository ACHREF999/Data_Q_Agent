"""Evidence retrieval (read-only): distinct values, row queries, per-group summaries."""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from tools.common import ToolError, paginate, require_columns, value_shape
from tools.conditions import RowCondition, build_mask

RESULT_BUDGET = 8500   # chars; the registry truncates results above 9000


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


# ---------------------------------------------------------------- group_summary
class GroupSummaryArgs(BaseModel):
    group_by: list[str] = Field(min_length=1, max_length=3, description="Column(s) defining the groups.")
    column: str | None = Field(None, description="Column summarised inside each group (omit to get group sizes only).")
    summarize: Literal["values", "shapes"] = Field(
        "values", description="values: most frequent values of `column` per group. shapes: its format patterns "
        "(A=uppercase a=lowercase 9=digit), e.g. which groups use which format.")
    conditions: list[RowCondition] = Field(default_factory=list, description="AND-combined row filters applied first.")
    sort: Literal["largest", "most_distinct", "smallest"] = Field(
        "largest", description="largest: biggest groups first. most_distinct: groups where `column` varies most.")
    top_k: int = Field(3, ge=1, le=10, description="Values/shapes shown per group.")
    offset: int = Field(0, ge=0)
    limit: int = Field(25, ge=1, le=60)


def group_summary(ctx, args: GroupSummaryArgs) -> dict:
    """One call instead of many queries: how `column` looks inside every group of `group_by`."""
    df = ctx.df
    cols = [c for c in args.group_by if c != "row_id"]
    if not cols:
        raise ToolError("group_by needs at least one real column (row_id identifies single rows).")
    if args.column and args.column in cols:
        raise ToolError("column must not be one of the group_by columns")
    require_columns(df, cols + ([args.column] if args.column else []))
    mask = build_mask(df, args.conditions, None)
    data = df.loc[mask, cols + ([args.column] if args.column else [])]
    if args.column and args.summarize == "shapes":
        data = data.assign(**{args.column: data[args.column].map(value_shape)})
    sizes = data.groupby(cols, sort=False).size()
    if args.column:
        distinct = data.groupby(cols, sort=False)[args.column].nunique()
        counts = data.groupby(cols + [args.column], sort=False).size().sort_index()
    order = {"largest": sizes.sort_values(ascending=False, kind="stable"),
             "smallest": sizes.sort_values(kind="stable")}.get(args.sort)
    if order is None:   # most_distinct
        order = (distinct.sort_values(ascending=False, kind="stable") if args.column
                 else sizes.sort_values(ascending=False, kind="stable"))
    keys = list(order.index[args.offset: args.offset + args.limit])

    def describe(key, top_k):
        k = key if isinstance(key, tuple) else (key,)
        item = {"group": dict(zip(cols, k)), "n_rows": int(sizes[key])}
        if args.column:
            top = counts.loc[k].sort_values(ascending=False).head(top_k) if len(cols) > 1 else \
                counts.loc[key].sort_values(ascending=False).head(top_k)
            item["n_distinct"] = int(distinct[key])
            item["top"] = [{"value": v, "count": int(n)} for v, n in top.items()]
        return item

    top_k = args.top_k
    while True:   # shrink instead of getting truncated
        groups = [describe(k, top_k) for k in keys]
        if len(json.dumps(groups, default=str)) <= RESULT_BUDGET or (top_k == 1 and len(keys) <= 5):
            break
        if top_k > 1:
            top_k -= 1
        else:
            keys = keys[: max(5, len(keys) // 2)]
    out = {"rows_matched": int(mask.sum()), "n_groups": int(len(sizes)), "offset": args.offset,
           "returned": len(groups), "has_more": args.offset + len(groups) < len(sizes)}
    if args.column:
        out["groups_where_column_varies"] = int((distinct > 1).sum())
    out["groups"] = groups
    return out
