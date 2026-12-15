import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fineval.data import load_phrasebank, make_splits  # noqa: E402
from fineval.metrics import score  # noqa: E402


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
