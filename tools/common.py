"""Small helpers shared by all tools."""
from __future__ import annotations

from difflib import SequenceMatcher

import pandas as pd


class ToolError(Exception):
    """An expected problem (unknown column, stale preview...).

    The registry turns it into an error message for the LLM, so the agent can
    correct itself instead of the whole run crashing.
    """


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ToolError(f"Unknown column(s) {missing}. Available columns: {list(df.columns)}")


def paginate(items: list, offset: int, limit: int) -> dict:
    """Return one page of a fully computed result, plus how much exists in total."""
    page = items[offset: offset + limit]
    return {
        "total": len(items),
        "offset": offset,
        "returned": len(page),
        "has_more": offset + len(page) < len(items),
        "items": page,
    }


def string_similarity(a: str, b: str) -> float:
    """Edit-based similarity in [0, 1]. 1.0 = identical."""
    return round(SequenceMatcher(None, a, b).ratio(), 3)


def value_shape(value: str, max_len: int = 40) -> str:
    """Abstract a value into its 'shape': A=uppercase, a=lowercase, 9=digit.

    '07:10 AM' -> '99:99 AA'.  Comparing shapes reveals format inconsistencies
    without knowing what the column means.
    """
    out = []
    for ch in value[:max_len]:
        if ch.isdigit():
            out.append("9")
        elif ch.isalpha():
            out.append("A" if ch.isupper() else "a")
        else:
            out.append(ch)
    return "".join(out) + ("…" if len(value) > max_len else "")
