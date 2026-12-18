"""Track B2 costs: $ per 1,000 test predictions at the hosted model's prices.

Prices the hosted runs (results/track_b2/<setup>/) and, for comparison, Qwen's token counts from
the local runs (results/track_b/<setup>/) at the same prices. Qwen's tokenizer is not OpenAI's, so
the Qwen rows are an approximation. Input is priced in full, with no cached-input discount.

    python scripts/costs_b2.py
"""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path("results")
SETUPS = ["b0", "b1", "b1-json"]


def main():
    pricing = json.loads((RESULTS / "track_b2" / "pricing.json").read_text(encoding="utf-8"))
    usd_in = pricing["usd_per_1m_tokens"]["input"] / 1e6
    usd_out = pricing["usd_per_1m_tokens"]["output"] / 1e6
    rows = []
    for track in ("track_b2", "track_b"):
        for setup in SETUPS:
            s = json.loads((RESULTS / track / setup / "summary.json").read_text(encoding="utf-8"))
            m = s["test"]
            p, c = m["prompt_tokens_per_example"], m["completion_tokens_per_example"]
            rows.append({
                "tokens_from": s["model"], "setup": setup,
                "test_accuracy": round(m["accuracy"], 4),
                "prompt_tokens_per_example": round(p, 1), "completion_tokens_per_example": round(c, 1),
                "usd_per_1000_predictions": round(1000 * (p * usd_in + c * usd_out), 4),
            })
    df = pd.DataFrame(rows)
    df.insert(0, "priced_at", pricing["model"])
    out = RESULTS / "track_b2" / "costs.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
