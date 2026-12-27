"""Tracks B0 and B1: score the LLM with the hand-written prompt (b0) or a GEPA-optimized one (b1).
B1-json scores the saved B1 program with DSPy's JSONAdapter from the first call, instead of DSPy's
default adapter (XMLAdapter in DSPy 3.5, which retries with JSON when it cannot parse a reply).

Needs a local Ollama server with the model pulled (`ollama pull qwen2.5:3b-instruct`).

    python scripts/run_llm.py b0
    python scripts/run_llm.py b1 --max-metric-calls 4000
    python scripts/run_llm.py b1 --program results/track_b/b1/program.json   # re-score, no GEPA
    python scripts/run_llm.py b1-json                                          # saved B1 program, JSONAdapter

Track B2 runs the same three setups on a hosted model, with the saved B1 program (no GEPA). It reads
OPENAI_API_KEY from the environment:

    python scripts/run_llm.py b0      --model openai/gpt-5.4-mini --out results/track_b2
    python scripts/run_llm.py b1      --model openai/gpt-5.4-mini --out results/track_b2 --program results/track_b/b1/program.json
    python scripts/run_llm.py b1-json --model openai/gpt-5.4-mini --out results/track_b2

GEPA sees train (for reflection) and dev (to pick the best prompt) only. Test is scored one sentence
at a time, like Track A, and nothing is chosen on it. The committed B0 and B1 runs scored it twice,
because the first run counted tokens wrong. Writes results/track_b/<track>/.
"""
import argparse
import json
import time
from pathlib import Path

import dspy
import pandas as pd

from fineval.llm import feedback_metric, make_lm, make_program, predict_timed, to_examples

SAVED_B1 = "results/track_b/b1/program.json"
from fineval.metrics import score


def cost_breakdown(r: pd.DataFrame) -> dict:
    """Retry rate, and how much latency and how many tokens come from the first call vs. retries."""
    total_tok = r["prompt_tokens"] + r["completion_tokens"]
    first_tok = r["first_prompt_tokens"] + r["first_completion_tokens"]
    retry_lat = r["latency_s"] - r["first_latency_s"]
    return {
        "retry_rate": float((r["calls"] > 1).mean()),
        "sentences_with_retry": int((r["calls"] > 1).sum()),
        "lm_calls_per_example": float(r["calls"].mean()),
        "prompt_tokens_per_example": float(r["prompt_tokens"].mean()),
        "completion_tokens_per_example": float(r["completion_tokens"].mean()),
        "latency_mean_ms": float(1000 * r["latency_s"].mean()),
        "first_attempt_latency_mean_ms": float(1000 * r["first_latency_s"].mean()),
        "retry_latency_mean_ms": float(1000 * retry_lat.mean()),
        "retry_latency_share": float(retry_lat.sum() / r["latency_s"].sum()),
        "first_attempt_tokens_per_example": float(first_tok.mean()),
        "retry_tokens_per_example": float((total_tok - first_tok).mean()),
        "retry_token_share": float((total_tok - first_tok).sum() / total_tok.sum()),
    }


def evaluate(program, lm, df, out_dir, name):
    r = predict_timed(program, lm, list(df["text"]))
    m = score(df["label"], r["pred"], latencies_s=r["latency_s"],
              tokens=r["prompt_tokens"] + r["completion_tokens"])
    m.update(cost_breakdown(r))
    per_sentence = pd.DataFrame({
        "text": df["text"], "label": df["label"], "pred": r["pred"], "calls": r["calls"],
        "latency_ms": (1000 * r["latency_s"]).round(1), "first_latency_ms": (1000 * r["first_latency_s"]).round(1),
        "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
        "first_prompt_tokens": r["first_prompt_tokens"], "first_completion_tokens": r["first_completion_tokens"],
    })
    # Has sentence text: run scripts/export_results.py before committing.
    per_sentence.to_csv(out_dir / f"{name}_preds.csv", index=False)
    print(f"  {name}: acc {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  invalid {m['invalid_rate']:.3f}  "
          f"p50 {m['latency_p50_ms']:.0f} ms  tokens {m['tokens_per_example']:.0f}  retry rate {m['retry_rate']:.3f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track", choices=["b0", "b1", "b1-json"])
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--reflection-model", default=None, help="defaults to --model")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/track_b")
    ap.add_argument("--max-metric-calls", type=int, default=4000, help="GEPA budget (b1 only)")
    ap.add_argument("--threads", type=int, default=4, help="parallel requests during GEPA (b1 only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--program", default=None,
                    help="b1: score a saved program.json instead of running GEPA; "
                         f"b1-json: the program to score (default {SAVED_B1})")
    args = ap.parse_args()
    hosted = "/" in args.model
    if args.track == "b1-json" and not args.program:
        args.program = SAVED_B1
    if hosted and args.track == "b1" and not args.program:
        ap.error("for a hosted model, pass --program: GEPA runs only on the local model")

    splits = {s: pd.read_csv(Path(args.splits) / f"{s}.csv") for s in ("train", "dev", "test")}
    out_dir = Path(args.out) / args.track
    out_dir.mkdir(parents=True, exist_ok=True)

    lm = make_lm(args.model)
    # b0 and b1 keep DSPy's default adapter (XMLAdapter in DSPy 3.5); GEPA optimized B1's
    # instruction under it. b1-json asks for JSON from the first call.
    json_first = args.track == "b1-json"
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter() if json_first else None)
    program = make_program()
    info = {"track": args.track, "model": args.model, "adapter": "JSONAdapter" if json_first else "default"}
    if hosted:
        info["reasoning_effort"] = lm.kwargs.get("reasoning_effort")

    if args.program and args.track != "b0":
        program.load(args.program)
        # Keep the record of how the program was optimized from the run that made it.
        prev = Path(args.program).parent / "summary.json"
        if prev.exists():
            old = json.loads(prev.read_text())
            info.update({k: old[k] for k in ("reflection_model", "max_metric_calls", "seed", "optimize_minutes")
                         if k in old})
            if json_first:
                info["optimized_with_adapter"] = "default (XMLAdapter in DSPy 3.5)"
            if old.get("model") != args.model:
                info["optimized_for_model"] = old.get("model")
        info["rescored_from"] = Path(args.program).as_posix()
    elif args.track == "b1":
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
