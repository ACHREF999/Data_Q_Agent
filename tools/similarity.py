"""Find values within a column that may represent the same thing (read-only).

Two methods:
- normalized_key: values that become identical after lowercasing and removing
  punctuation/spaces ('U.S.A' / 'usa' / 'U S A'). Cheap and precise.
- fuzzy: character n-gram cosine similarity over all distinct values
  ('birmingham' / 'birmxngham'). Finds typos, but similar != same.

Optional context_columns show what *other* columns say for each value, which is
the evidence needed to tell look-alikes apart (Georgia+Atlanta vs Georgia+Tbilisi).
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from tools.common import ToolError, paginate, require_columns, string_similarity

MAX_DISTINCT_FUZZY = 20000
MAX_PAIRS = 5000
CANDIDATE_COSINE = 0.4


class FindSimilarValuesArgs(BaseModel):
    column: str
    method: Literal["normalized_key", "fuzzy"] = "normalized_key"
    min_similarity: float = Field(0.8, ge=0.5, le=1.0, description="Fuzzy only: minimum edit similarity (0-1) between two values.")
    ignore_values: list[str] = Field(default_factory=list, description="exact values (not substrings) to leave out")
    context_columns: list[str] = Field(default_factory=list, max_length=3,
                                       description="Show the most common values of these columns for each candidate value.")
    offset: int = Field(0, ge=0)
    limit: int = Field(20, ge=1, le=50)


def _context(df, column: str, value: str, context_columns: list[str]) -> dict:
    rows = df[df[column] == value]
    return {c: rows[c].value_counts().head(3).to_dict() for c in context_columns}


def find_similar_values(ctx, args: FindSimilarValuesArgs) -> dict:
    df = ctx.df
    require_columns(df, [args.column] + args.context_columns)
    vc = df[args.column].value_counts()
    vc = vc[~vc.index.isin(args.ignore_values)]

    if args.method == "normalized_key":
        keys = vc.index.map(lambda v: re.sub(r"[\W_]+", "", v.casefold()))
        clusters = []
        for key, idx in vc.groupby(keys).groups.items():
            if len(idx) < 2:
                continue
            variants = [{"value": v, "count": int(vc[v])} for v in sorted(idx, key=lambda v: -vc[v])]
            clusters.append({"normalized_key": key, "total_count": sum(x["count"] for x in variants), "variants": variants})
        clusters.sort(key=lambda c: -c["total_count"])
        page = paginate(clusters, args.offset, args.limit)
        if args.context_columns:
            for c in page["items"]:
                for v in c["variants"]:
                    v["context"] = _context(df, args.column, v["value"], args.context_columns)
        return {"column": args.column, "method": args.method, "clusters": page}

    # fuzzy
    values = list(vc.index)
    if len(values) > MAX_DISTINCT_FUZZY:
        raise ToolError(f"{len(values)} distinct values is too many for fuzzy matching; use ignore_values or normalized_key.")
    if len(values) < 2:
        return {"column": args.column, "method": args.method, "pairs": paginate([], 0, args.limit)}
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), lowercase=True).fit_transform(values)
    pairs, truncated = [], False
    for start in range(0, len(values), 500):
        block = (X[start: start + 500] @ X.T).tocoo()
        for i, j, s in zip(block.row, block.col, block.data):
            gi = start + i
            # n-gram cosine is only a cheap candidate filter; edit similarity decides
            if j > gi and s >= CANDIDATE_COSINE:
                edit = string_similarity(values[gi], values[j])
                if edit >= args.min_similarity:
                    pairs.append((gi, j, edit))
        if len(pairs) > MAX_PAIRS:
            truncated = True
            break
    pairs.sort(key=lambda p: -p[2])
    items = []
    for i, j, s in pairs:
        a, b = values[i], values[j]
        items.append({"value_a": a, "count_a": int(vc[a]), "value_b": b, "count_b": int(vc[b]),
                      "edit_similarity": s})
    page = paginate(items, args.offset, args.limit)
    if args.context_columns:
        for it in page["items"]:
            it["context_a"] = _context(df, args.column, it["value_a"], args.context_columns)
            it["context_b"] = _context(df, args.column, it["value_b"], args.context_columns)
    return {"column": args.column, "method": args.method, "pairs": page,
            "truncated_search": truncated,
            "hint": "A rare value very similar to a frequent one is a typo candidate. Check context before merging."}
