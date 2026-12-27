"""The README's significance table has to follow from the committed predictions."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_models", ROOT / "scripts" / "compare_models.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


@pytest.mark.parametrize("a, b, p", [(5, 5, 1.0), (1, 0, 1.0), (0, 6, 2 / 64), (10, 2, 2 * (1 + 12 + 66) / 4096)])
def test_exact_p_known_values(a, b, p):
    assert cm.exact_p(a, b) == cm.exact_p(b, a) == pytest.approx(p)


def test_only_disagreements_count(tmp_path):
    """Four sentences: both right, both wrong, only the first right, only the second right."""
    def save(name, preds):
        pd.DataFrame({"test_idx": range(4), "label": ["neutral"] * 4, "pred": preds}).to_csv(tmp_path / name, index=False)
    save("a.csv", ["neutral", "positive", "neutral", "positive"])
    save("b.csv", ["neutral", "positive", "positive", "neutral"])
    a, b = cm.right(tmp_path, "a.csv"), cm.right(tmp_path, "b.csv")
    assert ((a & ~b).sum(), (b & ~a).sum()) == (1, 1)


def test_committed_comparisons_and_readme_follow_from_the_predictions():
    df = cm.compare(ROOT / "results")
    pd.testing.assert_frame_equal(df, pd.read_csv(ROOT / "results" / "analysis" / "mcnemar.csv"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for line in cm.table(df):
        assert line in readme, line
