"""Are the accuracy differences in the README more than chance? Exact McNemar tests on the test set.

    python scripts/compare_models.py

Two setups answer the same 339 sentences, so only the sentences where one is right and the other
wrong say anything about which is better. Under chance those split evenly. For fine-tuned models every
training seed is compared on its own.

Reads the exported prediction CSVs and writes results/analysis/mcnemar.csv, one row per pair of runs.
Prints the README's table, with ranges over the seeds.
"""
import argparse
from math import comb
from pathlib import Path

import pandas as pd

FINBERT = [f"track_a/yiyanghkust__finbert-pretrain/seed{s}_test_preds.csv" for s in range(3)]
DISTILBERT = [f"track_a/distilbert-base-uncased/seed{s}_test_preds.csv" for s in range(3)]
QWEN = {k: [f"track_b/{k}/test_preds.csv"] for k in ("b0", "b1")}
GPT = {k: [f"track_b2/{k}/test_preds.csv"] for k in ("b0", "b1")}
COMPARISONS = [  # (label, runs of the first setup, runs of the second)
    ("Qwen: GEPA prompt vs. one-line prompt", QWEN["b1"], QWEN["b0"]),
    ("FinBERT vs. Qwen with the GEPA prompt", FINBERT, QWEN["b1"]),
    ("DistilBERT vs. Qwen with the GEPA prompt", DISTILBERT, QWEN["b1"]),
    ("gpt-5.4-mini vs. FinBERT", GPT["b0"], FINBERT),
    ("gpt-5.4-mini: one-line prompt vs. GEPA prompt", GPT["b0"], GPT["b1"]),
    ("FinBERT vs. DistilBERT", FINBERT, DISTILBERT),
]


def exact_p(a: int, b: int) -> float:
    """How often chance alone splits a + b sentences at least this unevenly."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def right(results: Path, rel: str) -> pd.Series:
    df = pd.read_csv(results / rel).set_index("test_idx").sort_index()
    return df["label"] == df["pred"]


def compare(results: Path) -> pd.DataFrame:
    rows = []
    for label, firsts, seconds in COMPARISONS:
        for a in firsts:
            for b in seconds:
                x, y = right(results, a), right(results, b)
                assert x.index.equals(y.index), f"{a} and {b} cover different sentences"
                only_first, only_second = int((x & ~y).sum()), int((y & ~x).sum())
                rows.append({"comparison": label, "first": a, "second": b, "only_first_right": only_first,
                             "only_second_right": only_second,
                             "p": float(f"{exact_p(only_first, only_second):.3g}")})
    return pd.DataFrame(rows)


def _range(values, fmt=str) -> str:
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def _p(p: float) -> str:
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.05 else f"{p:.2f}" if p < 0.995 else "1"


def table(df: pd.DataFrame) -> list[str]:
    lines = ["| comparison | only the first is right | only the second is right | p |", "|---|---|---|---|"]
    for label, g in df.groupby("comparison", sort=False):
        lines.append(f"| {label} | {_range(g['only_first_right'])} | {_range(g['only_second_right'])} | "
                     f"{_range(g['p'], _p)} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    results = Path(args.results)
    df = compare(results)
    out = results / "analysis" / "mcnemar.csv"
    df.to_csv(out, index=False)
    print("\n".join(table(df)))
    print(f"\nwrote {out.as_posix()}")


if __name__ == "__main__":
    main()
