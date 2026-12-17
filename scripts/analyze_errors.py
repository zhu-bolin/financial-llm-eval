"""Failure-mode analysis on the test split: FinBERT vs. the zero-shot (B0) and GEPA (B1) LLM.

    python scripts/analyze_errors.py

FinBERT is seed 2: its test accuracy (95.6%) is the median of the three seeds and equals the
3-seed mean in the README. Per-class metrics are also written for seeds 0 and 1.

Reads the exported prediction CSVs (test_idx, label, pred) and writes results/analysis/:
    confusion_<model>.csv   gold label (rows) x prediction (columns), counts
    confusion_matrices.png  the three matrices side by side
    confusions.csv          every gold -> predicted error pair, count per model
    per_class.csv           precision, recall, F1 and support per class and model
    error_overlap.csv       how the three models' errors overlap
    finbert_seeds.csv       FinBERT errors per seed, and how many all three seeds share
    retries.csv             B0/B1 sentences that needed an LM retry, by right or wrong label
    errors.csv              every test row at least one model gets wrong (no sentence text)

Sentence text never goes into results/. Example sentences for the README are printed to
stdout, read from data/splits/test.csv: the shortest sentences (fewest words) in each overlap
group, ties broken by test_idx.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

FINBERT_DIR = "track_a/yiyanghkust__finbert-pretrain"
FINBERT_SEED = 2
MODELS = {  # key -> (prediction file under results/, panel title)
    "finbert": (f"{FINBERT_DIR}/seed{FINBERT_SEED}_test_preds.csv", f"FinBERT, fine-tuned (seed {FINBERT_SEED})"),
    "b0": ("track_b/b0/test_preds.csv", "Qwen2.5-3B, zero-shot (B0)"),
    "b1": ("track_b/b1/test_preds.csv", "Qwen2.5-3B, GEPA prompt (B1)"),
}
# Error-overlap groups: name -> (definition, rule on the three "wrong" columns)
GROUPS = {
    "all_wrong": ("wrong for FinBERT, B0 and B1",
                  lambda f, b0, b1: f & b0 & b1),
    "llm_only": ("wrong for both B0 and B1, right for FinBERT",
                 lambda f, b0, b1: ~f & b0 & b1),
    "b0_wrong_b1_right": ("wrong for B0, right for B1 (fixed by GEPA)",
                          lambda f, b0, b1: b0 & ~b1),
    "b1_wrong_b0_right": ("wrong for B1, right for B0 (broken by GEPA)",
                          lambda f, b0, b1: ~b0 & b1),
    "finbert_only": ("wrong for FinBERT, right for both B0 and B1",
                     lambda f, b0, b1: f & ~b0 & ~b1),
}
# Sequential blue ramp, light (near zero) to dark (steps 100-700 of the reference palette).
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT_DARK, TEXT_LIGHT, TEXT_SECONDARY = "#191919", "#ffffff", "#666666"


def load_preds(results: Path, rel: str) -> pd.DataFrame:
    df = pd.read_csv(results / rel)
    assert "text" not in df.columns and list(df.columns[:3]) == ["test_idx", "label", "pred"], \
        f"{rel}: run scripts/export_results.py first"
    return df.set_index("test_idx").sort_index()


def confusion(df: pd.DataFrame, labels: list[str], pred_cols: list[str]) -> pd.DataFrame:
    cm = pd.crosstab(df["label"], df["pred"]).reindex(index=labels, columns=pred_cols, fill_value=0)
    cm.index.name, cm.columns.name = "gold", "pred"
    return cm


def per_class(name: str, df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(df["label"], df["pred"], labels=labels, average=None, zero_division=0)
    return pd.DataFrame({"model": name, "class": labels, "precision": p.round(4), "recall": r.round(4),
                         "f1": f.round(4), "support": s})


def plot(cms: dict, titles: dict, accs: dict, out: Path):
    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    fig, axes = plt.subplots(1, len(cms), figsize=(12.6, 4.4), dpi=200, gridspec_kw={"wspace": 0.08})
    plt.rcParams["font.family"] = "DejaVu Sans"
    for n, (ax, (key, cm)) in enumerate(zip(axes, cms.items())):
        counts = cm.to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)
        im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                ink = TEXT_LIGHT if share[i, j] >= 0.5 else TEXT_DARK
                ax.text(j, i - 0.08, f"{counts[i, j]}", ha="center", va="center", fontsize=12,
                        color=ink, fontweight="bold")
                ax.text(j, i + 0.22, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=8.5, color=ink)
        # 2px surface gaps between cells
        ax.set_xticks(np.arange(-0.5, counts.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, counts.shape[0]), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(counts.shape[1]), cm.columns, color=TEXT_DARK)
        # The panels share rows, so only the first one names them.
        ax.set_yticks(range(counts.shape[0]), cm.index if n == 0 else [], color=TEXT_DARK)
        ax.set_xlabel("predicted", color=TEXT_SECONDARY)
        if n == 0:
            ax.set_ylabel("gold label", color=TEXT_SECONDARY)
        ax.set_title(f"{titles[key]}\naccuracy {accs[key]:.1%}", fontsize=10.5, color=TEXT_DARK)
        for side in ax.spines.values():
            side.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, format=lambda v, _: f"{v:.0%}")
    cbar.set_label("share of the gold class's test sentences", color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors=TEXT_SECONDARY)
    fig.suptitle("Test-set confusion matrices (339 sentences). Each cell shows a count and its share of the row.",
                 fontsize=10, color=TEXT_SECONDARY, x=0.45, y=0.02)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--examples-per-group", type=int, default=2)
    args = ap.parse_args()
    results = Path(args.results)
    out = results / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    preds = {k: load_preds(results, rel) for k, (rel, _) in MODELS.items()}
    gold = preds["finbert"]["label"]
    for k, df in preds.items():
        assert df["label"].equals(gold), f"{k}: gold labels differ"
    labels = sorted(gold.unique())  # negative, neutral, positive
    pred_cols = labels + sorted({p for df in preds.values() for p in df["pred"]} - set(labels))  # "invalid" if any

    # Confusion matrices, the error pairs, and per-class metrics.
    cms = {k: confusion(df, labels, pred_cols) for k, df in preds.items()}
    for k, cm in cms.items():
        cm.to_csv(out / f"confusion_{k}.csv")
    pairs = pd.DataFrame([{"gold": g, "pred": p, **{k: int(cms[k].loc[g, p]) for k in cms}}
                          for g in labels for p in pred_cols if g != p])
    pairs["total"] = pairs[list(cms)].sum(axis=1)
    pairs = pairs.sort_values(["total", "gold", "pred"], ascending=[False, True, True])
    pairs.to_csv(out / "confusions.csv", index=False)

    pc = [per_class(f"finbert_seed{s}", load_preds(results, f"{FINBERT_DIR}/seed{s}_test_preds.csv"), labels)
          for s in (0, 1, 2)]
    pc += [per_class(k, preds[k], labels) for k in ("b0", "b1")]
    pd.concat(pc).to_csv(out / "per_class.csv", index=False)

    # Error overlap.
    wrong = pd.DataFrame({k: df["pred"] != df["label"] for k, df in preds.items()})
    groups = {g: rule(wrong["finbert"], wrong["b0"], wrong["b1"]) for g, (_, rule) in GROUPS.items()}
    overlap = pd.DataFrame([{"group": g, "definition": GROUPS[g][0], "count": int(m.sum())} for g, m in groups.items()])
    overlap.to_csv(out / "error_overlap.csv", index=False)
    any_wrong = wrong.any(axis=1)
    errors = pd.DataFrame({"label": gold, **{k: df["pred"] for k, df in preds.items()}})[any_wrong]
    for g, m in groups.items():
        errors[g] = m[any_wrong].astype(int)
    errors.reset_index().to_csv(out / "errors.csv", index=False)

    # FinBERT seed stability: how many of each seed's errors do the other two seeds also get wrong?
    seed_wrong = {s: load_preds(results, f"{FINBERT_DIR}/seed{s}_test_preds.csv")["pred"] != gold for s in (0, 1, 2)}
    all_three = seed_wrong[0] & seed_wrong[1] & seed_wrong[2]
    pd.DataFrame([{"seed": s, "errors": int(w.sum()), "also_wrong_in_other_two_seeds": int(all_three.sum())}
                  for s, w in seed_wrong.items()]).to_csv(out / "finbert_seeds.csv", index=False)
    fb_err = wrong["finbert"]
    also = fb_err & all_three

    # LLM retries (DSPy adapter retry after a parse failure), by whether the final label was right.
    retry_rows = []
    for k in ("b0", "b1"):
        if "calls" not in preds[k].columns:
            continue
        retried = preds[k]["calls"] > 1
        for outcome, mask in (("all", wrong[k] | ~wrong[k]), ("correct", ~wrong[k]), ("wrong", wrong[k])):
            retry_rows.append({"model": k, "outcome": outcome, "sentences": int(mask.sum()),
                               "with_retry": int((retried & mask).sum()),
                               "retry_rate": round(float(retried[mask].mean()), 4) if mask.any() else None})
    retries = pd.DataFrame(retry_rows)
    if not retries.empty:
        retries.to_csv(out / "retries.csv", index=False)

    accs = {k: float((df["pred"] == df["label"]).mean()) for k, df in preds.items()}
    plot(cms, {k: t for k, (_, t) in MODELS.items()}, accs, out / "confusion_matrices.png")

    # Report.
    print(f"wrote {out.as_posix()}/")
    print("\nerrors per model:", {k: int(v) for k, v in wrong.sum().items()})
    print(f"FinBERT seed {FINBERT_SEED} errors also wrong in seeds 0 and 1: {int(also.sum())} of {int(fb_err.sum())}")
    print("\nconfusions (gold -> pred):\n" + pairs.to_string(index=False))
    print("\nerror overlap:\n" + overlap.to_string(index=False))
    print("\nper class:\n" + pd.concat(pc).to_string(index=False))
    if not retries.empty:
        print("\nretries:\n" + retries.to_string(index=False))

    split = Path(args.splits) / "test.csv"
    if not split.exists():
        print(f"\n(no {split}: skipping example sentences)")
        return
    text = pd.read_csv(split)["text"]
    nwords = text.str.split().str.len()
    print("\nexamples (shortest sentences per group):")
    for g, m in groups.items():
        idx = sorted(m[m].index, key=lambda i: (nwords[i], i))[:args.examples_per_group]
        for i in idx:
            print(f"  [{g}] test_idx {i}: gold {gold[i]}; FinBERT {preds['finbert']['pred'][i]}, "
                  f"B0 {preds['b0']['pred'][i]}, B1 {preds['b1']['pred'][i]}\n      {text[i]}")


if __name__ == "__main__":
    main()
