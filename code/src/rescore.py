"""Re-read saved raw outputs with the current tool/parser, so that every run is scored identically."""
import json

import pandas as pd

from data import RESULTS
from evaluate import read_answer
from prompts import KIND


def main():
    for meta in sorted([*RESULTS.glob("val/*.json"), *RESULTS.glob("test/*.json")]):
        info = json.loads(meta.read_text(encoding="utf8"))
        if info["strategy"] not in KIND:
            continue
        df = pd.read_csv(meta.with_suffix(".csv"), dtype=str, keep_default_na=False)
        before = df.pred.copy()
        df["pred"], df["error"] = zip(*(read_answer(t, KIND[info["strategy"]]) for t in df.output))
        df.to_csv(meta.with_suffix(".csv"), index=False)
        info["unparsed"] = int(df.pred.isna().sum())
        if "gold" in df:
            info["accuracy"] = round(float((df.pred == df.gold).mean()), 4)
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf8")
        print(meta.parent.name, info["name"], "changed:", int((before != df.pred.fillna("")).sum()), info.get("accuracy"))


if __name__ == "__main__":
    main()
