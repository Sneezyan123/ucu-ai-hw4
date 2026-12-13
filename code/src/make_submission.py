"""Turn saved test predictions of one run into a valid Kaggle file (it does NOT upload anything).

  python src/make_submission.py --run mamay_sft --out submissions/mamay_sft.csv
"""
import argparse
import re
from fractions import Fraction

import pandas as pd

from data import RESULTS, read

CANONICAL = re.compile(r"-?(0|[1-9]\d*)(\.\d*[1-9]|/[1-9]\d*)?")


def is_canonical(a):
    if not CANONICAL.fullmatch(a):
        return False
    return "/" not in a or (str(Fraction(a)) == a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pred = pd.read_csv(RESULTS / "test" / f"{a.run}.csv", dtype=str, keep_default_na=False).set_index("id").pred
    sub = read("sample_submission.csv")
    assert set(sub.id) == set(pred.index) and pred.index.is_unique
    sub["answer"] = sub.id.map(pred)
    empty = int((sub.answer == "").sum())
    sub.loc[sub.answer == "", "answer"] = "0"
    assert sub.answer.map(is_canonical).all(), sub[~sub.answer.map(is_canonical)]
    sub.to_csv(a.out, index=False, lineterminator="\n")
    print(f"{a.out}: {len(sub)} rows, {empty} without a model answer (written as 0)")


if __name__ == "__main__":
    main()
