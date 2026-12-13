"""Majority vote over several runs of the same model. Ties are won by the run listed first.

  python src/vote.py --split val --runs mamay_tool_sft mamay_tool_fewshot mamay_tool_sft_fewshot --name mamay_vote3

A run may cover only the rows where the first two runs disagree (evaluate.py --disagree): elsewhere two
equal votes already decide, so the result is the same as with a full third run.
"""
import argparse
import json
from collections import Counter

import pandas as pd

from data import RESULTS


def load_pred(split, run):
    return pd.read_csv(RESULTS / split / f"{run}.csv", dtype=str, keep_default_na=False)


def disagreement_ids(split, runs):
    a, b = (load_pred(split, r).set_index("id").pred for r in runs)
    b = b.reindex(a.index)
    return set(a.index[(a != b) | (a == "")])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--name", required=True)
    a = p.parse_args()
    out = load_pred(a.split, a.runs[0])
    votes = [load_pred(a.split, r).set_index("id").pred.to_dict() for r in a.runs]

    def decide(i):
        ballots = [v[i] for v in votes if v.get(i)]
        return Counter(ballots).most_common(1)[0][0] if ballots else ""  # insertion order breaks ties

    first = out.pred.copy()
    out["pred"] = out.id.map(decide)
    out["output"] = ["" for _ in out.id]
    out.to_csv(RESULTS / a.split / f"{a.name}.csv", index=False)
    info = {"name": a.name, "strategy": "vote", "runs": a.runs, "n": len(out), "unparsed": int((out.pred == "").sum()),
            "changed_vs_first": int((out.pred != first).sum())}
    if "gold" in out:
        info["accuracy"] = round(float((out.pred == out.gold).mean()), 4)
    (RESULTS / a.split / f"{a.name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf8")
    print(info)


if __name__ == "__main__":
    main()
