"""Tests for the Track B helpers. No Ollama, network or GPU: the program and LM are fakes."""
import time
from datetime import datetime

import pytest

dspy = pytest.importorskip("dspy")

from fineval.llm import feedback_metric, predict_timed  # noqa: E402


class FakeLM:
    """Stands in for dspy.LM: only `history` is used. Like DSPy, each entry is stamped when the
    response arrives, and the oldest entry is dropped when history is full."""

    def __init__(self, max_history=10_000):
        self.history = []
        self.max_history = max_history

    def record(self, prompt_tokens, completion_tokens, seconds=0.0):
        time.sleep(seconds)  # time the "call" takes before its response arrives
        if len(self.history) >= self.max_history:
            self.history.pop(0)
        self.history.append({"timestamp": datetime.now().isoformat(),
                             "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                       "total_tokens": prompt_tokens + completion_tokens}})


class FakeProgram:
    """Each sentence maps to (LM calls as (prompt, completion[, seconds]) tuples, label or exception)."""

    def __init__(self, lm, script):
        self.lm, self.script = lm, script

    def __call__(self, sentence):
        calls, outcome = self.script[sentence]
        for call in calls:
            self.lm.record(*call)
        if isinstance(outcome, Exception):
            raise outcome
        return dspy.Prediction(sentiment=outcome)


def gold(label):
    return dspy.Example(sentence="Net sales rose 5 %.", sentiment=label).with_inputs("sentence")


def test_feedback_metric_right():
    out = feedback_metric(gold("positive"), dspy.Prediction(sentiment="positive"))
    assert out.score == 1.0
    assert "Correct" in out.feedback


def test_feedback_metric_wrong():
    out = feedback_metric(gold("positive"), dspy.Prediction(sentiment="neutral"))
    assert out.score == 0.0
    assert "'neutral'" in out.feedback and "positive" in out.feedback


def test_predict_timed_valid_out_of_label_and_raising():
    lm = FakeLM()
    program = FakeProgram(lm, {
        "a": ([(100, 5)], "positive"),
        "b": ([(100, 5)], "bullish"),                        # not one of the labels
        "c": ([(100, 5)], ValueError("could not parse")),   # adapter gives up
    })
    r = predict_timed(program, lm, ["a", "b", "c"])
    assert r["pred"].tolist() == ["positive", "invalid", "invalid"]
    assert (r["latency_s"] >= 0).all() and len(r) == 3
    assert r["prompt_tokens"].tolist() == [100, 100, 100] and r["completion_tokens"].tolist() == [5, 5, 5]
    assert r["calls"].tolist() == [1, 1, 1]


def test_predict_timed_sums_every_call_for_a_sentence():
    # A parse failure followed by the JSON-adapter retry: two history entries for one sentence.
    lm = FakeLM()
    lm.record(999, 999)  # an earlier call that must not be counted
    program = FakeProgram(lm, {"retry": ([(200, 10), (230, 12)], "neutral"), "once": ([(150, 4)], "negative")})
    r = predict_timed(program, lm, ["retry", "once"])
    assert r["pred"].tolist() == ["neutral", "negative"]
    assert r["calls"].tolist() == [2, 1]
    assert r["prompt_tokens"].tolist() == [430, 150] and r["completion_tokens"].tolist() == [22, 4]
    assert r["first_prompt_tokens"].tolist() == [200, 150] and r["first_completion_tokens"].tolist() == [10, 4]


def test_predict_timed_splits_latency_between_first_call_and_retry():
    lm = FakeLM()
    program = FakeProgram(lm, {"retry": ([(200, 10, 0.05), (230, 12, 0.15)], "neutral")})
    row = predict_timed(program, lm, ["retry"]).iloc[0]
    assert 0.04 <= row["first_latency_s"] <= 0.12          # roughly the first call's 0.05 s
    assert row["latency_s"] - row["first_latency_s"] >= 0.14  # the retry's 0.15 s is the rest
    assert row["first_latency_s"] <= row["latency_s"]


def test_predict_timed_counts_calls_before_an_exception():
    lm = FakeLM()
    program = FakeProgram(lm, {"x": ([(200, 10), (230, 12)], RuntimeError("both adapters failed"))})
    r = predict_timed(program, lm, ["x"])
    assert r["pred"].tolist() == ["invalid"] and r["calls"].tolist() == [2]
    assert r["prompt_tokens"].tolist() == [430] and r["completion_tokens"].tolist() == [22]


def test_predict_timed_when_history_is_full():
    # DSPy drops the oldest entry once history is full, so the length stops growing.
    lm = FakeLM(max_history=3)
    for _ in range(3):
        lm.record(1, 1)
    program = FakeProgram(lm, {"s": ([(200, 10), (230, 12)], "positive")})
    r = predict_timed(program, lm, ["s"])
    assert r["calls"].tolist() == [2]
    assert r["prompt_tokens"].tolist() == [430] and r["completion_tokens"].tolist() == [22]


def test_a_server_that_never_answers_is_an_error_not_a_wrong_answer():
    lm = FakeLM()
    program = FakeProgram(lm, {"a": ([(100, 5)], "positive"), "b": ([], ConnectionError("connection refused"))})
    with pytest.raises(ConnectionError):
        predict_timed(program, lm, ["a", "b"])
