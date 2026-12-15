"""Shared metrics so every model is scored the same way."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import LABELS


def score(y_true, y_pred, latencies_s=None, tokens=None) -> dict:
    """Accuracy and macro F1, plus cost numbers when given.

    Unparseable LLM outputs should be passed as "invalid": they count as wrong.
    """
    y_true, y_pred = list(y_true), list(y_pred)
    out = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "invalid_rate": float(np.mean([p not in LABELS for p in y_pred])),
    }
    if latencies_s is not None:
        lat = np.asarray(latencies_s, dtype=float)
        out["latency_p50_ms"] = float(np.percentile(lat, 50) * 1000)
        out["latency_p95_ms"] = float(np.percentile(lat, 95) * 1000)
    if tokens is not None:
        out["tokens_per_example"] = float(np.mean(tokens))
    return out
