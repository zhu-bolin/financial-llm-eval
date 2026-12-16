"""Tracks B0 and B1: score the LLM with the hand-written prompt (b0) or a GEPA-optimized one (b1).

Needs a local Ollama server with the model pulled (`ollama pull qwen2.5:3b-instruct`).

    python scripts/run_llm.py b0
    python scripts/run_llm.py b1 --max-metric-calls 4000

GEPA sees train (for reflection) and dev (to pick the best prompt) only. Test is scored once
per track, one sentence at a time, like Track A. Writes results/track_b/<track>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import dspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fineval.llm import feedback_metric, make_lm, make_program, predict_timed, to_examples  # noqa: E402
from fineval.metrics import score  # noqa: E402


def evaluate(program, lm, df, out_dir, name):
    preds, lat, toks = predict_timed(program, lm, list(df["text"]))
    m = score(df["label"], preds, latencies_s=lat, tokens=toks)
    df.assign(pred=preds).to_csv(out_dir / f"{name}_preds.csv", index=False)
    print(f"  {name}: acc {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  invalid {m['invalid_rate']:.3f}  "
          f"p50 {m['latency_p50_ms']:.0f} ms  tokens {m['tokens_per_example']:.0f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track", choices=["b0", "b1"])
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--reflection-model", default=None, help="defaults to --model")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/track_b")
    ap.add_argument("--max-metric-calls", type=int, default=4000, help="GEPA budget (b1 only)")
    ap.add_argument("--threads", type=int, default=4, help="parallel requests during GEPA (b1 only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    splits = {s: pd.read_csv(Path(args.splits) / f"{s}.csv") for s in ("train", "dev", "test")}
    out_dir = Path(args.out) / args.track
    out_dir.mkdir(parents=True, exist_ok=True)

    lm = make_lm(args.model)
    dspy.configure(lm=lm)
    program = make_program()
    info = {"track": args.track, "model": args.model}

    if args.track == "b1":
        reflection_lm = make_lm(args.reflection_model or args.model, temperature=1.0, max_tokens=2048)
        gepa = dspy.GEPA(metric=feedback_metric, max_metric_calls=args.max_metric_calls,
                         reflection_lm=reflection_lm, num_threads=args.threads, seed=args.seed,
                         track_stats=True, log_dir=str(out_dir / "gepa_logs"))
        t0 = time.perf_counter()
        program = gepa.compile(program, trainset=to_examples(splits["train"]),
                               valset=to_examples(splits["dev"]))
        info.update(reflection_model=args.reflection_model or args.model,
                    max_metric_calls=args.max_metric_calls, seed=args.seed,
                    optimize_minutes=round((time.perf_counter() - t0) / 60, 1))
        program.save(str(out_dir / "program.json"))

    info["instruction"] = program.signature.instructions
    print(f"instruction:\n{info['instruction']}\n")
    info["dev"] = evaluate(program, lm, splits["dev"], out_dir, "dev")
    info["test"] = evaluate(program, lm, splits["test"], out_dir, "test")
    (out_dir / "summary.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
