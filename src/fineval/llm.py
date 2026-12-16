"""Tracks B0 and B1: an instruction-tuned LLM classifying sentiment through one DSPy program.

B0 runs the program with the hand-written instruction below. B1 is the same program after
GEPA has rewritten the instruction using train and dev only, so any gap between the two
comes from prompt optimization alone.
"""
import time
from typing import Literal

import dspy
import pandas as pd

from .data import LABELS

BASE_INSTRUCTION = "Classify the sentiment of a sentence from financial news as negative, neutral or positive."


class Sentiment(dspy.Signature):
    __doc__ = BASE_INSTRUCTION
    sentence: str = dspy.InputField()
    sentiment: Literal["negative", "neutral", "positive"] = dspy.OutputField()


def make_lm(model="qwen2.5:3b-instruct", temperature=0.0, max_tokens=256,
            api_base="http://localhost:11434/v1"):
    """A model served by a local Ollama server (Ollama ignores the API key)."""
    return dspy.LM(f"ollama_chat/{model}", api_base=api_base, api_key="ollama",
                   temperature=temperature, max_tokens=max_tokens, cache=False)


def make_program():
    return dspy.Predict(Sentiment)


def to_examples(df: pd.DataFrame):
    return [dspy.Example(sentence=t, sentiment=y).with_inputs("sentence")
            for t, y in zip(df["text"], df["label"])]


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """1 if the label is right, else 0. The text feedback is what GEPA's reflection model reads."""
    got = getattr(pred, "sentiment", None)
    if got == gold.sentiment:
        return dspy.Prediction(score=1.0, feedback=f"Correct: the sentiment is {gold.sentiment}.")
    return dspy.Prediction(score=0.0, feedback=(
        f"Wrong: predicted {got!r}, but annotators labeled this sentence {gold.sentiment}. "
        "Think about what in the sentence signals that label for an investor."))


def predict_timed(program, lm, texts):
    """One sentence at a time. Returns labels ("invalid" when unparseable), latencies and tokens."""
    preds, lat, toks = [], [], []
    for t in texts:
        start = time.perf_counter()
        try:
            label = program(sentence=t).sentiment
        except Exception:  # unparseable output: counted as wrong by fineval.metrics.score
            label = "invalid"
        lat.append(time.perf_counter() - start)
        preds.append(label if label in LABELS else "invalid")
        usage = (lm.history[-1].get("usage") or {}) if lm.history else {}
        toks.append(usage.get("total_tokens", 0))
    return preds, lat, toks
