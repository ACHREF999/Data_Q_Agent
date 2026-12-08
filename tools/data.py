"""Loading tables. Everything is read as strings: no silent type coercion,
no automatic NaN conversion ('NA', '' and 'null' stay what they are)."""
from __future__ import annotations

import pandas as pd


def load_table(path: str, id_column: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if id_column:
        df = df.set_index(id_column)
    else:
        df.index = range(1, len(df) + 1)
    df.index = df.index.astype(str)
    df.index.name = "row_id"
    return df


def save_table(df: pd.DataFrame, path: str, id_column: str | None = None) -> None:
    out = df.reset_index()
    if id_column:
        out = out.rename(columns={"row_id": id_column})
    out.to_csv(path, index=False)
