"""Collect all validation runs into tables: overall accuracy, accuracy per skill, list of errors."""
import json
import math

import pandas as pd

from data import RESULTS


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def typical_error_ids():
    """(problem id, wrong value) -> id of the typical school mistake from train.csv."""
    train = pd.read_csv(RESULTS.parent / "train.csv", dtype=str, keep_default_na=False)
    return {(r.id, e["value"]): e["id"] for r in train.itertuples() for e in json.loads(r.typical_errors or "[]")}


def main():
    known, overall, skills, errors = typical_error_ids(), [], {}, []
    for path in sorted((RESULTS / "val").glob("*.json")):
        info = json.loads(path.read_text(encoding="utf8"))
        df = pd.read_csv(path.with_suffix(".csv"), dtype=str, keep_default_na=False)
        ok = df.pred == df.gold
        lo, hi = wilson(ok.sum(), len(df))
        wrong = df[~ok].copy()
        wrong["typical_error"] = [known.get((i, p), "") for i, p in zip(wrong.id, wrong.pred)]
        wrong.insert(0, "run", info["name"])
        errors.append(wrong)
        overall.append({"run": info["name"], "n": len(df), "correct": int(ok.sum()), "accuracy": f"{ok.mean():.1%}",
                        "95% CI": f"{lo:.1%} - {hi:.1%}", "unparsed": info["unparsed"],
                        "typical school mistakes": int((wrong.typical_error != "").sum())})
        skills[info["name"]] = ok.groupby(df.skill).mean().mul(100).round(0).astype(int)
    overall = pd.DataFrame(overall).sort_values("correct", ascending=False)
    table = pd.DataFrame(skills)[overall.run.tolist()]
    table.insert(0, "n", df.skill.value_counts())
    overall.to_csv(RESULTS / "summary.csv", index=False)
    table.to_csv(RESULTS / "per_skill.csv")
    pd.concat(errors).to_csv(RESULTS / "errors.csv", index=False)
    print(overall.to_string(index=False), "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
