"""Tracks B0 and B1: an instruction-tuned LLM classifying sentiment through one DSPy program.

B0 runs the program with the hand-written instruction below. B1 is the same program after
GEPA has rewritten the instruction using train and dev only, so any gap between the two
comes from prompt optimization alone.
"""
import time
from datetime import datetime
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
    """A model served by a local Ollama server (Ollama ignores the API key).

    A model name with a provider prefix, e.g. "openai/gpt-5.4-mini", goes to that hosted API
    instead (see make_hosted_lm).
    """
    if "/" in model:
        return make_hosted_lm(model)
    return dspy.LM(f"ollama_chat/{model}", api_base=api_base, api_key="ollama",
                   temperature=temperature, max_tokens=max_tokens, cache=False)


def make_hosted_lm(model="openai/gpt-5.4-mini", reasoning_effort="none"):
    """A hosted model, e.g. OpenAI's. DSPy reads the key from the environment (OPENAI_API_KEY).

    GPT-5-family models accept only their default temperature, and DSPy requires
    max_tokens >= 16000 for them. With reasoning effort "none" they answer directly.
    """
    return dspy.LM(model, reasoning_effort=reasoning_effort, max_tokens=16000, cache=False)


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


def _entries_since(history, marker):
    """History entries added after `marker` (the last entry before a call, or None).

    DSPy caps history and drops the oldest entry when full, so positions shift: find the
    marker by identity instead of remembering the old length.
    """
    if marker is None:
        return list(history)
    for i in range(len(history) - 1, -1, -1):
        if history[i] is marker:
            return list(history[i + 1:])
    return list(history)  # the marker itself was dropped: everything left is new


def _usage(entry):
    u = entry.get("usage") or {}
    return (u.get("prompt_tokens") or 0), (u.get("completion_tokens") or 0)


def _seconds_between(start: datetime, entry) -> float:
    """Seconds from `start` to when DSPy recorded `entry` (its timestamp is set when the response arrives)."""
    try:
        return (datetime.fromisoformat(entry["timestamp"]) - start).total_seconds()
    except (KeyError, TypeError, ValueError):
        return float("nan")


def predict_timed(program, lm, texts) -> pd.DataFrame:
    """Classify one sentence at a time and record what each sentence cost.

    Returns one row per sentence:
        pred                  the label, or "invalid" when unparseable
        latency_s             wall time for the whole sentence
        calls                 LM calls the sentence made: 2+ when DSPy's adapter retried after a
                              parse failure (e.g. falling back to JSON)
        prompt_tokens, completion_tokens              summed over every call
        first_prompt_tokens, first_completion_tokens  the first call only
        first_latency_s       start of the sentence to the first call's response; the rest of
                              latency_s is retries and parsing
    Calls made before an exception are counted too. If the model never replied, the exception is
    raised again: a server that's down says nothing about the model, so it can't count as a wrong answer.
    """
    rows = []
    for t in texts:
        marker = lm.history[-1] if lm.history else None
        started = datetime.now()
        start = time.perf_counter()
        try:
            label = program(sentence=t).sentiment
        except Exception:
            if not _entries_since(lm.history, marker):
                raise  # no reply at all
            label = "invalid"  # unparseable output: counted as wrong by fineval.metrics.score
        latency = time.perf_counter() - start
        entries = _entries_since(lm.history, marker)
        usage = [_usage(e) for e in entries]
        rows.append({
            "pred": label if label in LABELS else "invalid",
            "latency_s": latency,
            "calls": len(entries),
            "prompt_tokens": sum(u[0] for u in usage),
            "completion_tokens": sum(u[1] for u in usage),
            "first_prompt_tokens": usage[0][0] if usage else 0,
            "first_completion_tokens": usage[0][1] if usage else 0,
            "first_latency_s": min(_seconds_between(started, entries[0]), latency) if entries else latency,
        })
    return pd.DataFrame(rows, columns=["pred", "latency_s", "calls", "prompt_tokens", "completion_tokens",
                                       "first_prompt_tokens", "first_completion_tokens", "first_latency_s"])
