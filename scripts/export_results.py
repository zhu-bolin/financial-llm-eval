"""Strip sentence text from prediction CSVs so they can be committed.

Financial PhraseBank is CC BY-NC-SA 3.0, so committed prediction files replace the sentence
with a row index into the split file. Any other columns (LM calls, tokens, latency) are kept:

    text,label,pred,...  ->  test_idx,label,pred,...      (dev files get dev_idx)

    python scripts/export_results.py

Rows are matched to data/splits/<split>.csv by position and checked: a file is only rewritten
if every row's text and label equal the split file's. Running it again on exported files
re-checks their labels against the split and leaves them unchanged.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

SPLIT_FROM_NAME = re.compile(r"(?:^|_)(train|dev|test)_preds\.csv$")


def export_file(path: Path, splits_dir: Path) -> str:
    m = SPLIT_FROM_NAME.search(path.name)
    if not m:
        raise ValueError(f"{path}: can't tell the split from the file name")
    split = m.group(1)
    idx_col = f"{split}_idx"
    ref = pd.read_csv(splits_dir / f"{split}.csv")
    df = pd.read_csv(path)

    if "text" in df.columns:
        if len(df) != len(ref):
            raise ValueError(f"{path}: {len(df)} rows, but {split}.csv has {len(ref)}")
        if not (df["text"].equals(ref["text"]) and df["label"].equals(ref["label"])):
            raise ValueError(f"{path}: rows don't line up with {split}.csv")
        out = df.drop(columns="text")
        out.insert(0, idx_col, range(len(df)))
        out.to_csv(path, index=False)
        return "stripped"

    if list(df.columns[:3]) != [idx_col, "label", "pred"]:
        raise ValueError(f"{path}: unexpected columns {list(df.columns)}")
    if not df["label"].reset_index(drop=True).equals(ref["label"].iloc[df[idx_col]].reset_index(drop=True)):
        raise ValueError(f"{path}: labels don't match {split}.csv at {idx_col}")
    return "already exported, checked"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--splits", default="data/splits")
    args = ap.parse_args()

    files = sorted(Path(args.results).rglob("*_preds.csv"))
    if not files:
        sys.exit(f"no *_preds.csv files under {args.results}/")
    for f in files:
        print(f"{export_file(f, Path(args.splits)):26s} {f.as_posix()}")


if __name__ == "__main__":
    main()
