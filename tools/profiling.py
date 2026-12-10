"""Dataset- and column-level profiling (read-only)."""
from __future__ import annotations

import json

import pandas as pd
from pydantic import BaseModel, Field

from tools.common import require_columns, value_shape

RESULT_BUDGET = 8500   # chars; the registry truncates results above 9000


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- profile_dataset
class ProfileDatasetArgs(BaseModel):
    sample_rows: int = Field(5, ge=0, le=8, description="Number of random example rows to include.")


def profile_dataset(ctx, args: ProfileDatasetArgs) -> dict:
    df = ctx.df
    columns = []
    value_to_columns: dict[str, list[tuple[str, int]]] = {}
    for col in df.columns:
        vc = df[col].value_counts()
        numeric_share = pd.to_numeric(df[col], errors="coerce").notna().mean()
        columns.append({
            "column": col,
            "n_distinct": int(len(vc)),
            "distinct_ratio": round(len(vc) / len(df), 3),
            "most_frequent": vc.index[0],
            "most_frequent_share": round(vc.iloc[0] / len(df), 3),
            "numeric_share": round(float(numeric_share), 3),
        })
        for value, n in vc.head(20).items():
            value_to_columns.setdefault(value, []).append((col, int(n)))

    # Non-numeric values that recur as frequent values in several columns are often
    # placeholders for "missing" (e.g. '', 'NULL', 'n/a'). We report, the agent judges.
    recurring = [
        {"value": v, "n_columns": len(cs), "total_count": sum(n for _, n in cs), "columns": [c for c, _ in cs][:8]}
        for v, cs in value_to_columns.items()
        if len(cs) >= 2 and not _is_number(v)
    ]
    recurring.sort(key=lambda r: (r["n_columns"], r["total_count"]), reverse=True)

    sample = df.sample(min(args.sample_rows, len(df)), random_state=0).reset_index().to_dict(orient="records")
    out = {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "columns": columns,
        "values_recurring_across_columns": recurring[:10],
        "sample_rows": sample,
        "note": "All values are strings. Recurring non-numeric values may be missing-value placeholders.",
    }
    # wide tables: show fewer sample rows rather than have the result truncated
    while sample and len(json.dumps(out, default=str)) > RESULT_BUDGET:
        sample.pop()
    if len(sample) < args.sample_rows:
        out["sample_rows_note"] = f"{len(sample)} of {args.sample_rows} sample rows shown (result size limit); use query_rows for more."
    return out


# ---------------------------------------------------------------- profile_column
class ProfileColumnArgs(BaseModel):
    columns: list[str] = Field(min_length=1, max_length=6, description="Up to 6 columns profiled in one call.")
    top_k: int = Field(8, ge=1, le=30, description="How many top values / shapes per column.")


def profile_column(ctx, args: ProfileColumnArgs) -> dict:
    require_columns(ctx.df, args.columns)
    return {
        "shape_legend": "A=uppercase a=lowercase 9=digit, other chars kept",
        "profiles": [_profile_one(ctx.df, c, args.top_k) for c in args.columns],
    }


def _profile_one(df: pd.DataFrame, column: str, top_k: int) -> dict:
    s = df[column]
    vc = s.value_counts()

    shapes = s.map(value_shape)
    shape_counts = shapes.value_counts()
    shape_example = s.groupby(shapes).first()
    lengths = s.str.len()
    numeric = pd.to_numeric(s, errors="coerce")
    numeric_share = float(numeric.notna().mean())

    lower_groups = s.drop_duplicates().groupby(s.drop_duplicates().str.casefold()).size()

    result = {
        "column": column,
        "n_distinct": int(len(vc)),
        "top_values": [{"value": v, "count": int(n)} for v, n in vc.head(top_k).items()],
        "singleton_values": {"count": int((vc == 1).sum()), "examples": list(vc[vc == 1].index[:8])},
        "shapes": {
            "n_distinct_shapes": int(len(shape_counts)),
            "top": [{"shape": sh, "count": int(n), "example": shape_example[sh]} for sh, n in shape_counts.head(min(top_k, 5)).items()],
        },
        "length": {"min": int(lengths.min()), "max": int(lengths.max()), "mean": round(float(lengths.mean()), 1)},
        "numeric_share": round(numeric_share, 3),
        "values_with_leading_or_trailing_spaces": int((s != s.str.strip()).sum()),
        "case_variant_groups": int((lower_groups > 1).sum()),
    }
    if numeric_share > 0.5:
        q = numeric.dropna()
        result["numeric_summary"] = {k: round(float(v), 4) for k, v in {
            "min": q.min(), "p01": q.quantile(0.01), "median": q.median(), "p99": q.quantile(0.99), "max": q.max()}.items()}
    return result
