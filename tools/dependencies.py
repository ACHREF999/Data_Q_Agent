"""Relationships between columns (read-only).

A functional dependency (FD)  A -> B  means: rows with the same A should have the
same B (e.g. a zip code determines a city).  An *approximate* FD that holds for
98% of rows is strong evidence that the other 2% contain errors -- in A or in B.

These tools discover and inspect such patterns from the data alone. They never
decide what is an error; they return the evidence.
"""
from __future__ import annotations

import json
from itertools import combinations
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from tools.common import ToolError, paginate, require_columns, string_similarity


def _group_stats(codes: pd.DataFrame, lhs: list[str], rhs: str) -> tuple[float, int, int, int] | None:
    """Return (confidence, support_rows, groups_2plus, violating_groups) or None."""
    g = codes.groupby(lhs + [rhs], sort=False).size()
    levels = list(range(len(lhs)))
    size = g.groupby(level=levels).sum()
    top = g.groupby(level=levels).max()
    n_values = g.groupby(level=levels).size()
    multi = size >= 2
    support = int(size[multi].sum())
    if support == 0:
        return None
    confidence = float(top[multi].sum()) / support
    return confidence, support, int(multi.sum()), int((n_values[multi] > 1).sum())


# ---------------------------------------------------------------- find_dependencies
class FindDependenciesArgs(BaseModel):
    columns: list[str] | None = Field(None, description="Restrict the search to these columns (default: all).")
    max_lhs_size: Literal[1, 2] = Field(1, description="2 also tests pairs of columns as determinants (slower).")
    min_confidence: float = Field(0.9, ge=0.5, le=1.0)
    min_support_rows: int = Field(20, ge=2, description="Ignore dependencies supported by fewer rows (in groups of size >= 2).")
    ignore_values: list[str] = Field(default_factory=list, description="Rows holding these exact values (not substrings), e.g. missing-value placeholders, are excluded per check.")
    limit: int = Field(40, ge=1, le=100)


def discover_dependencies(df: pd.DataFrame, cols: list[str], max_lhs_size: int = 1, min_confidence: float = 0.9,
                          min_support_rows: int = 20, ignore_values: list[str] | None = None) -> tuple[list, list, list]:
    """Return (approximate, exact, key_like): dependency dicts (lhs, rhs, confidence, ...) over `cols`."""
    n = len(df)
    codes = pd.DataFrame({c: pd.factorize(df[c])[0] for c in cols}, index=df.index)
    ignored = {c: df[c].isin(ignore_values) for c in cols} if ignore_values else None

    key_like = [c for c in cols if df[c].nunique() / n > 0.95]
    candidates = [c for c in cols if c not in key_like]
    targets = [c for c in cols if df[c].nunique() > 1]

    def stats(lhs: list[str], rhs: str):
        sub = codes[lhs + [rhs]]
        if ignored is not None:
            bad = ignored[rhs].copy()
            for c in lhs:
                bad |= ignored[c]
            sub = sub[~bad]
        return _group_stats(sub, lhs, rhs)

    approximate, exact, single_conf = [], [], {}
    lhs_sets = [[c] for c in candidates]
    if max_lhs_size == 2:
        lhs_sets += [list(p) for p in combinations(candidates, 2)
                     if codes[list(p)].drop_duplicates().shape[0] / n <= 0.95]

    for lhs in lhs_sets:
        for rhs in targets:
            if rhs in lhs:
                continue
            # minimality: skip a pair if one of its members already explains rhs
            if len(lhs) == 2 and max(single_conf.get((lhs[0], rhs), 0), single_conf.get((lhs[1], rhs), 0)) >= min_confidence:
                continue
            res = stats(lhs, rhs)
            if res is None:
                continue
            conf, support, groups, violating = res
            if len(lhs) == 1:
                single_conf[(lhs[0], rhs)] = conf
            if support < min_support_rows or conf < min_confidence:
                continue
            item = {"lhs": lhs, "rhs": rhs, "confidence": round(conf, 4), "support_rows": support,
                    "groups_with_2plus_rows": groups, "violating_groups": violating}
            (exact if violating == 0 else approximate).append(item)

    approximate.sort(key=lambda d: (-d["confidence"], -d["support_rows"]))
    return approximate, exact, key_like


def find_dependencies(ctx, args: FindDependenciesArgs) -> dict:
    df = ctx.df
    cols = args.columns or list(df.columns)
    require_columns(df, cols)
    approximate, exact, key_like = discover_dependencies(df, cols, args.max_lhs_size, args.min_confidence,
                                                         args.min_support_rows, args.ignore_values)
    return {
        "approximate_dependencies": approximate[: args.limit],
        "n_approximate": len(approximate),
        "exact_dependencies": [f"{' + '.join(d['lhs'])} -> {d['rhs']}" for d in exact][:60],
        "n_exact": len(exact),
        "key_like_columns": key_like,
        "interpretation": "Approximate dependencies (confidence < 1) hold for most rows but are broken by a few: "
                          "possible errors on either side, or a dependency that is not real. "
                          "Inspect them with check_dependency before acting.",
    }


# ---------------------------------------------------------------- check_dependency
RESULT_BUDGET = 8000   # chars; the registry truncates results above 9000


class CheckDependencyArgs(BaseModel):
    lhs: list[str] = Field(min_length=1, max_length=3, description="Determinant column(s).")
    rhs: list[str] = Field(min_length=1, max_length=6, description="Dependent column(s), up to 6; each is checked separately against lhs.")
    ignore_values: list[str] = Field(default_factory=list, description="Exact values (not substrings) that do not count as "
                                     "evidence (e.g. placeholders): rows holding them in lhs or rhs are left out of the groups.")
    offset: int = Field(0, ge=0)
    limit: int | None = Field(None, ge=1, le=50, description="Violating groups shown per rhs (default 15 for one rhs, 2 for several; use one rhs to see more).")


def _check_one(df: pd.DataFrame, lhs: list[str], rhs: str, ignore: list[str], offset: int, limit: int, n_other: int) -> dict:
    lhs_ok = ~df[lhs].isin(ignore).any(axis=1)
    valid = lhs_ok & ~df[rhs].isin(ignore)
    sub = df.loc[valid, lhs + [rhs]]

    cnt = sub.groupby(lhs + [rhs], sort=False).size().rename("n").reset_index()
    cnt["group_total"] = cnt.groupby(lhs)["n"].transform("sum")
    cnt["n_values"] = cnt.groupby(lhs)["n"].transform("size")
    viol = cnt[cnt["n_values"] > 1].sort_values(["group_total", "n"], ascending=[False, False])

    groups, minority_rows, ties, similar, dissimilar = [], 0, 0, 0, 0
    for key, grp in viol.groupby(lhs, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        grp = grp.sort_values("n", ascending=False)
        top_n = int(grp["n"].iloc[0])
        tie = int((grp["n"] == top_n).sum()) > 1
        majority = None if tie else grp[rhs].iloc[0]
        ties += tie
        others = []
        for value, n in zip(grp[rhs].iloc[0 if tie else 1:], grp["n"].iloc[0 if tie else 1:]):
            sim = string_similarity(value, majority) if majority is not None else None
            if sim is not None:
                minority_rows += int(n)
                similar += sim >= 0.8
                dissimilar += sim < 0.5
            others.append({"value": value, "count": int(n), "similarity_to_majority": sim})
        groups.append({
            "lhs_values": dict(zip(lhs, key)),
            "group_size": int(grp["group_total"].iloc[0]),
            "majority_value": majority,
            "majority_share": round(top_n / int(grp["group_total"].iloc[0]), 3),
            "other_values": others[:n_other],
        })

    page = paginate(groups, offset, limit)
    for g in page["items"]:   # attach example row ids only for the returned page
        m = pd.Series(True, index=sub.index)
        for c, v in g["lhs_values"].items():
            m &= sub[c] == v
        for o in g["other_values"]:
            o["example_row_ids"] = list(sub.index[m & (sub[rhs] == o["value"])][:2])

    summary = {
        "violating_groups": len(groups),
        "groups_with_tied_majority": ties,
        "rows_disagreeing_with_a_clear_majority": minority_rows,
        "minority_values_similar_to_majority(>=0.8)": int(similar),
        "minority_values_dissimilar_to_majority(<0.5)": int(dissimilar),
    }
    if ignore:
        # cells holding an ignored value whose group has a clear majority among the other rows
        is_top = cnt["n"] == cnt.groupby(lhs)["n"].transform("max")
        n_top = is_top.groupby([cnt[c] for c in lhs]).transform("sum")
        clear = cnt.loc[is_top & (n_top == 1), lhs]
        ignored_cells = df.loc[lhs_ok & df[rhs].isin(ignore), lhs]
        summary["ignored_cells_in_groups_with_clear_majority"] = int(len(ignored_cells.merge(clear, on=lhs, how="inner")))
    return {"dependency": f"{' + '.join(lhs)} -> {rhs}", "rows_considered": int(valid.sum()),
            "summary": summary, "violating_groups": page}


def check_dependency(ctx, args: CheckDependencyArgs) -> dict:
    df = ctx.df
    require_columns(df, args.lhs + args.rhs)
    rhs_list = [c for c in dict.fromkeys(args.rhs) if c not in args.lhs]
    if not rhs_list:
        raise ToolError("rhs must contain at least one column that is not in lhs.")
    several = len(rhs_list) > 1
    limit = args.limit or (2 if several else 15)
    while True:   # keep the result readable: show fewer groups per rhs rather than get truncated
        results = [_check_one(df, args.lhs, rhs, args.ignore_values, args.offset, limit, 3 if several else 6)
                   for rhs in rhs_list]
        if limit == 0 or len(json.dumps(results, default=str)) <= RESULT_BUDGET:
            break
        limit = limit // 2 if limit > 2 else limit - 1
    return {
        "results": results,
        "hint": "Minority values SIMILAR to the majority look like typos: evidence for repairing them. Minority "
                "values UNLIKE the majority are NOT evidence of an error, especially in large blocks: they usually "
                "mean the group legitimately has several values (the dependency is not real) or that the error is "
                "in the lhs column. ignored_cells_in_groups_with_clear_majority counts cells (e.g. placeholders) "
                "that fill_from_dependency could fill from the group majority.",
    }
