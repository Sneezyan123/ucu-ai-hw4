"""Data loading and the fixed, skill-stratified train/validation split."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
VAL_FRACTION, SPLIT_SEED = 0.3, 42


def read(name):
    return pd.read_csv(ROOT / name, dtype=str, keep_default_na=False)


def load_split():
    """30% of every skill is validation; it is never used for prompts or training."""
    df = read("train.csv")
    val_ids = df.groupby("skill").sample(frac=VAL_FRACTION, random_state=SPLIT_SEED).id
    is_val = df.id.isin(val_ids)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
