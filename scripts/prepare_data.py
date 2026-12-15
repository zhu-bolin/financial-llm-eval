"""Make the fixed splits once, so every model is trained and tested on the same rows.

    python scripts/prepare_data.py data/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fineval.data import load_phrasebank, make_splits  # noqa: E402


def main(src, out_dir="data/splits"):
    df = load_phrasebank(src)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in make_splits(df).items():
        part.to_csv(out / f"{name}.csv", index=False)
        counts = part["label"].value_counts().to_dict()
        print(f"{name:5s} {len(part):5d} rows  {counts}")


if __name__ == "__main__":
    main(sys.argv[1])
