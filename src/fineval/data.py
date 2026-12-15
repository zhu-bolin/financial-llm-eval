"""Load Financial PhraseBank and make fixed train/dev/test splits.

Source files (from the original release, FinancialPhraseBank-v1.0) look like:
    Operating profit rose to EUR 13.1 mn from EUR 8.7 mn ...@positive
one sentence per line, ending in "@" plus the label, Latin-1 encoded.

Which file sets the agreement level among annotators:
    Sentences_AllAgree.txt, Sentences_75Agree.txt, Sentences_66Agree.txt, Sentences_50Agree.txt
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]


def load_phrasebank(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text, _, label = line.rpartition("@")
            label = label.strip().lower()
            if label not in LABELS or not text:
                raise ValueError(f"can't parse line: {line[:80]!r}")
            rows.append((text.strip(), label))
    df = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")
    return df.reset_index(drop=True)


def make_splits(df: pd.DataFrame, dev_frac=0.15, test_frac=0.15, seed=0) -> dict[str, pd.DataFrame]:
    """Stratified split. The test split is never used for training or prompt optimization."""
    rest, test = train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=seed)
    train, dev = train_test_split(rest, test_size=dev_frac / (1 - test_frac),
                                  stratify=rest["label"], random_state=seed)
    return {"train": train.reset_index(drop=True), "dev": dev.reset_index(drop=True),
            "test": test.reset_index(drop=True)}
