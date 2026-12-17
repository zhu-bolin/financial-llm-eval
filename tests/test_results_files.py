"""Committed prediction files must not contain Financial PhraseBank sentences (CC BY-NC-SA 3.0)."""
from pathlib import Path

import pandas as pd
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
PRED_FILES = sorted(RESULTS.rglob("*_preds.csv"))


@pytest.mark.skipif(not PRED_FILES, reason="no prediction files")
@pytest.mark.parametrize("path", PRED_FILES, ids=lambda p: p.relative_to(RESULTS).as_posix())
def test_prediction_files_have_no_text(path):
    cols = list(pd.read_csv(path, nrows=1).columns)
    split = path.name.removesuffix("_preds.csv").rsplit("_", 1)[-1]
    assert "text" not in cols, "run scripts/export_results.py"
    assert cols[:3] == [f"{split}_idx", "label", "pred"], f"unexpected columns: {cols}"
