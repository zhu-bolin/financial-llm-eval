import pandas as pd
import pytest

from fineval.data import LABELS, load_phrasebank, make_splits
from fineval.metrics import score


def _write_fake(path, n=200):
    labels = ["negative", "neutral", "positive"]
    lines = [f"Company {i} reported results for the quarter @{labels[i % 3]}" for i in range(n)]
    lines.append("Net sales fell 5 % to EUR 10 mn , down from EUR 10.5 mn@negative")
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def test_load_and_split(tmp_path):
    f = tmp_path / "Sentences_AllAgree.txt"
    _write_fake(f)
    df = load_phrasebank(f)
    assert set(df["label"]) == {"negative", "neutral", "positive"}
    splits = make_splits(df)
    texts = [set(s["text"]) for s in splits.values()]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])
    assert sum(len(s) for s in splits.values()) == len(df)


def test_score_counts_invalid_as_wrong():
    m = score(["positive", "negative"], ["positive", "I think it's bad"], latencies_s=[0.1, 0.3])
    assert m["accuracy"] == 0.5 and m["invalid_rate"] == 0.5
    assert m["latency_p50_ms"] == 200.0


def test_score_macro_f1_known_value():
    # negative: P 1, R 1/2, F1 2/3. neutral: P 1/2, R 1, F1 2/3. positive: F1 1. Macro F1 = 7/9.
    m = score(["negative", "negative", "neutral", "positive"],
              ["negative", "neutral", "neutral", "positive"])
    assert m["macro_f1"] == pytest.approx(7 / 9)
    assert m["accuracy"] == 0.75


def _imbalanced(n_neutral=600, n_positive=250, n_negative=150):
    """Roughly the class balance of PhraseBank AllAgree."""
    labels = ["neutral"] * n_neutral + ["positive"] * n_positive + ["negative"] * n_negative
    return pd.DataFrame({"text": [f"sentence {i}" for i in range(len(labels))], "label": labels})


def test_make_splits_is_stratified():
    df = _imbalanced()
    overall = df["label"].value_counts(normalize=True)
    splits = make_splits(df)
    assert [len(splits[s]) for s in ("train", "dev", "test")] == [700, 150, 150]
    for name, part in splits.items():
        counts = part["label"].value_counts()
        for label in LABELS:
            expected = overall[label] * len(part)
            assert abs(counts[label] - expected) <= 1, (name, label, counts[label], expected)


def test_make_splits_is_deterministic():
    df = _imbalanced()
    a, b = make_splits(df), make_splits(df)
    for s in ("train", "dev", "test"):
        pd.testing.assert_frame_equal(a[s], b[s])
    assert not make_splits(df, seed=1)["test"]["text"].equals(a["test"]["text"])
