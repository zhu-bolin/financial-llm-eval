"""Classify sentences you type, with the same DSPy program and LM settings as the evaluation.

    python scripts/demo.py                    # B0 prompt, local Qwen via Ollama
    python scripts/demo.py --b1               # B1 prompt (results/track_b/b1/program.json)
    python scripts/demo.py --b1 --json        # B1 prompt, JSONAdapter from the first call
    python scripts/demo.py --openai           # gpt-5.4-mini, as in track B2 (reads OPENAI_API_KEY)
    python scripts/demo.py --b1 --show        # also print the prompt and reply of every LM call

Press Enter on an empty line to quit.
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import dspy

from fineval.llm import make_lm, make_program, predict_timed

LOCAL_MODEL = "qwen2.5:3b-instruct"
HOSTED_MODEL = "openai/gpt-5.4-mini"
B1_PROGRAM = Path(__file__).resolve().parents[1] / "results" / "track_b" / "b1" / "program.json"
OLLAMA = "http://localhost:11434"


def check_ollama(model):
    """Exit with a one-line fix if Ollama isn't running or the model isn't pulled."""
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as r:
            names = {m.get("name") for m in json.load(r).get("models", [])}
    except OSError:
        sys.exit(f"Ollama isn't running at {OLLAMA}. Start the Ollama app (or run `ollama serve`) and try again.")
    if model not in names:
        sys.exit(f"Ollama doesn't have {model}. Run `ollama pull {model}` and try again.")


def check_openai_key():
    """Exit with a one-line fix if the key isn't set. The key itself is never printed."""
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit('OPENAI_API_KEY isn\'t set. In PowerShell: $env:OPENAI_API_KEY = "sk-..." (bash: export OPENAI_API_KEY=sk-...)')


def main():
    ap = argparse.ArgumentParser(description="Classify financial sentences interactively.")
    ap.add_argument("--b1", action="store_true", help="use the GEPA-optimized prompt (results/track_b/b1/program.json)")
    ap.add_argument("--json", action="store_true", help="use dspy.JSONAdapter from the first call")
    ap.add_argument("--openai", action="store_true", help=f"use {HOSTED_MODEL} (track B2); needs OPENAI_API_KEY")
    ap.add_argument("--show", action="store_true", help="print the prompt and reply of every LM call")
    args = ap.parse_args()

    if args.openai:
        check_openai_key()
        model = HOSTED_MODEL
    else:
        model = LOCAL_MODEL
        check_ollama(model)

    # Same LM, adapter and program as scripts/run_llm.py.
    lm = make_lm(model)
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter() if args.json else None)
    program = make_program()
    if args.b1:
        program.load(str(B1_PROGRAM))

    setup = f"{'B1' if args.b1 else 'B0'} prompt, {'JSONAdapter' if args.json else 'default adapter'}, {model}"
    print(f"{setup}. Type a sentence from financial news; press Enter on an empty line to quit.")

    while True:
        try:
            sentence = input("\nSentence: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not sentence:
            break

        # predict_timed is what the evaluation uses: it turns unparseable output into "invalid"
        # and counts every LM call the sentence made, including retries.
        r = predict_timed(program, lm, [sentence]).iloc[0]
        calls = int(r["calls"])
        if r["pred"] != "invalid":
            print(f"-> {r['pred']}")
        elif calls == 0:
            print("-> no reply from the model (is the server reachable and the key valid?)")
        else:
            print("-> invalid output")
        tokens = int(r["prompt_tokens"] + r["completion_tokens"])
        print(f"   LM calls: {calls}{'  (retried)' if calls > 1 else ''}, "
              f"{1000 * r['latency_s']:.0f} ms, {tokens:,} tokens")
        if args.show and calls:
            dspy.inspect_history(n=calls)


if __name__ == "__main__":
    main()
