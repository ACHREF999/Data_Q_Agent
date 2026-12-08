"""Download the six UniClean benchmark datasets.

Dirty files go to data/dirty/ (the only thing cleaning methods read).
Clean files go to data/ground_truth/ (read only by the evaluator after a run).
Tax and Soccer use the benchmark's 10k-row subsets to keep LLM costs manageable.

    python scripts/download_data.py
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/qzkinhit/UniClean-bench-Result/main/datasets_and_rules/original_datasets"
FILES = {
    "hospital": ("1_hospital/dirty_index.csv", "1_hospital/clean_index.csv"),
    "flights": ("2_flights/dirty_index.csv", "2_flights/clean_index.csv"),
    "beers": ("3_beers/dirty_index.csv", "3_beers/clean_index.csv"),
    "rayyan": ("4_rayyan/dirty_index.csv", "4_rayyan/clean_index.csv"),
    "tax": ("5_tax/subset_directly_dirty_index_10k.csv", "5_tax/subset_directly_clean_index_10k.csv"),
    "soccer": ("6_soccer/subset_directly_dirty_index_10k.csv", "6_soccer/subset_directly_clean_index_10k.csv"),
}


def fetch(rel: str) -> pd.DataFrame:
    with urllib.request.urlopen(f"{BASE}/{rel}") as r:
        return pd.read_csv(io.BytesIO(r.read()), dtype=str, keep_default_na=False)


def main() -> None:
    Path("data/dirty").mkdir(parents=True, exist_ok=True)
    Path("data/ground_truth").mkdir(parents=True, exist_ok=True)
    for name, (dirty_rel, clean_rel) in FILES.items():
        dirty, clean = fetch(dirty_rel), fetch(clean_rel)
        # some clean files contain more rows than the dirty subset: align on the row id
        clean = clean.drop_duplicates("index").set_index("index").loc[dirty["index"]].reset_index()
        assert list(dirty.columns) == list(clean.columns)
        dirty.to_csv(f"data/dirty/{name}.csv", index=False)
        clean.to_csv(f"data/ground_truth/{name}.csv", index=False)
        n_err = int((dirty.drop(columns="index").values != clean.drop(columns="index").values).sum())
        print(f"{name:9s} rows={len(dirty):6d} cols={dirty.shape[1] - 1:3d} error_cells={n_err}")


if __name__ == "__main__":
    main()
