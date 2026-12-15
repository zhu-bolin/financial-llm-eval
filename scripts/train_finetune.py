"""Track A: fine-tune a small transformer on the fixed splits and score it once on test.

    python scripts/train_finetune.py                       # DistilBERT, seeds 0 1 2
    python scripts/train_finetune.py --model yiyanghkust/finbert-pretrain --seeds 0

For each seed: train on train, keep the epoch with the best dev macro F1, then
score that checkpoint on test once. Latency is measured one sentence at a time
(batch size 1), the same way the LLM tracks will be timed.

Writes results/track_a/<model>/seed<k>.json, seed<k>_test_preds.csv and summary.json.
"""
import argparse
import copy
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Transformers 5 otherwise downloads optimized layers ("hub kernels") at load time. Use the
# built-in PyTorch layers so runs don't fetch remote code and are the same on every machine.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification,
                          BertTokenizerFast, get_linear_schedule_with_warmup)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fineval.data import LABELS  # noqa: E402
from fineval.metrics import score  # noqa: E402

LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(df, tok, max_len, batch_size, shuffle, seed=0):
    enc = tok(list(df["text"]), truncation=True, max_length=max_len)
    items = [{"input_ids": ids, "attention_mask": am, "labels": LABEL2ID[y]}
             for ids, am, y in zip(enc["input_ids"], enc["attention_mask"], df["label"])]

    def collate(rows):
        out = tok.pad([{k: r[k] for k in ("input_ids", "attention_mask")} for r in rows], return_tensors="pt")
        out["labels"] = torch.tensor([r["labels"] for r in rows])
        return out

    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        preds += model(**b).logits.argmax(-1).tolist()
    return [LABELS[p] for p in preds]


@torch.no_grad()
def timed_predict(model, tok, texts, device, max_len):
    """One sentence at a time, for latency comparable to per-request LLM calls."""
    model.eval()
    preds, lat, ntok = [], [], []
    for t in texts:
        start = time.perf_counter()
        enc = tok(t, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        p = model(**enc).logits.argmax(-1).item()
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - start)
        preds.append(LABELS[p])
        ntok.append(enc["input_ids"].shape[1])
    return preds, lat, ntok


def run_seed(args, seed, splits, device, out_dir):
    set_seed(seed)
    head = dict(num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, **head)
    except ValueError:
        # Older BERT repos (e.g. yiyanghkust/finbert-pretrain) ship only vocab.txt and a
        # config.json without "model_type", so the Auto classes can't tell what they are.
        tok = BertTokenizerFast.from_pretrained(args.model, do_lower_case=True)
        model = BertForSequenceClassification.from_pretrained(args.model, **head)
    model.to(device)

    train = batches(splits["train"], tok, args.max_len, args.batch_size, shuffle=True, seed=seed)
    dev = batches(splits["dev"], tok, args.max_len, 64, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best = {"dev_macro_f1": -1.0}
    best_state = None
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for b in train:
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        dev_m = score(splits["dev"]["label"], predict(model, dev, device))
        print(f"  seed {seed} epoch {epoch}: train loss {total / len(train):.4f}  "
              f"dev acc {dev_m['accuracy']:.4f}  dev macro F1 {dev_m['macro_f1']:.4f}")
        if dev_m["macro_f1"] > best["dev_macro_f1"]:
            best = {"epoch": epoch, "dev_accuracy": dev_m["accuracy"], "dev_macro_f1": dev_m["macro_f1"]}
            best_state = copy.deepcopy(model.state_dict())
    train_s = time.perf_counter() - t0

    # Test is scored once, with the checkpoint chosen on dev.
    model.load_state_dict(best_state)
    test = splits["test"]
    preds, lat, ntok = timed_predict(model, tok, list(test["text"]), device, args.max_len)
    test_m = score(test["label"], preds, latencies_s=lat, tokens=ntok)

    result = {"model": args.model, "seed": seed, "best": best, "train_seconds": round(train_s, 1),
              "test": test_m}
    (out_dir / f"seed{seed}.json").write_text(json.dumps(result, indent=2))
    test.assign(pred=preds).to_csv(out_dir / f"seed{seed}_test_preds.csv", index=False)
    print(f"  seed {seed} TEST: acc {test_m['accuracy']:.4f}  macro F1 {test_m['macro_f1']:.4f}  "
          f"p50 {test_m['latency_p50_ms']:.1f} ms  (best epoch {best['epoch']})")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/track_a")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor()
    print(f"model {args.model} on {device_name}")

    splits = {s: pd.read_csv(Path(args.splits) / f"{s}.csv") for s in ("train", "dev", "test")}
    out_dir = Path(args.out) / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [run_seed(args, s, splits, device, out_dir) for s in args.seeds]

    def agg(key):
        vals = np.array([r["test"][key] for r in results])
        return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}

    summary = {"model": args.model, "device": device_name, "seeds": args.seeds,
               "hparams": {k: getattr(args, k) for k in ("epochs", "lr", "batch_size", "max_len")},
               "n_train": len(splits["train"]), "n_test": len(splits["test"]),
               **{k: agg(k) for k in ("accuracy", "macro_f1", "latency_p50_ms", "latency_p95_ms",
                                      "tokens_per_example")},
               "train_seconds_mean": float(np.mean([r["train_seconds"] for r in results]))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
