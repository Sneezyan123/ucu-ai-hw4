"""Run one model + prompting strategy on the fixed validation split (or on test) and save raw outputs.

  python src/evaluate.py --model mamay --strategy tool
  python src/evaluate.py --model mamay --strategy tool_sft --adapter outputs/lora --split test
"""
import argparse
import json

import pandas as pd

from data import RESULTS, load_split, read
from prompts import KIND, MAX_NEW_TOKENS, build_messages, load_shots
from tool import extract_code, parse_text_answer, run_program


def read_answer(text, kind):
    """Model output -> (canonical answer | None, error | None)."""
    if kind == "tool":
        return run_program(extract_code(text))
    answer = parse_text_answer(text)
    return answer, None if answer else "no number in the output"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gemma", "mamay"], required=True)
    p.add_argument("--strategy", choices=list(KIND), required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--adapter")
    p.add_argument("--shots-model", choices=["gemma", "mamay"], help="Use a shared training example bank")
    p.add_argument("--name", help="run name, default <model>_<strategy>")
    p.add_argument("--limit", type=int)
    p.add_argument("--disagree", nargs=2, metavar="RUN", help="only rows where these two saved runs disagree")
    p.add_argument("--token-budget", type=int, default=9000)
    a = p.parse_args()

    from modeling import generate, load
    rows = load_split()[1] if a.split == "val" else read("test.csv")
    rows = rows.sample(a.limit, random_state=0) if a.limit else rows
    if a.disagree:
        from vote import disagreement_ids
        rows = rows[rows.id.isin(disagreement_ids(a.split, a.disagree))]
    shots = load_shots(a.strategy, a.shots_model or a.model)
    name = a.name or f"{a.model}_{a.strategy}"
    folder = RESULTS / a.split
    folder.mkdir(parents=True, exist_ok=True)

    partial = folder / f"{name}.partial.jsonl"  # finished batches, so that an interrupted run can continue
    done = dict(json.loads(line) for line in partial.read_text(encoding="utf8").splitlines()) if partial.exists() else {}
    todo = rows[~rows.id.isin(done)].to_dict("records")

    def save(batch):
        with open(partial, "a", encoding="utf8") as f:
            for k, texts in batch.items():
                done[todo[k]["id"]] = texts[0]
                f.write(json.dumps([todo[k]["id"], texts[0]], ensure_ascii=False) + "\n")

    if todo:
        model, tok = load(a.model, a.adapter)
        generate(model, tok, [build_messages(r, a.strategy, shots) for r in todo], MAX_NEW_TOKENS[a.strategy],
                 a.token_budget, on_batch=save)
    texts = [done[i] for i in rows.id]

    res = rows[[c for c in ("id", "skill", "statement", "answer") if c in rows]].rename(columns={"answer": "gold"})
    res["output"] = texts
    res["pred"], res["error"] = zip(*(read_answer(t, KIND[a.strategy]) for t in texts))
    res.to_csv(folder / f"{name}.csv", index=False)
    summary = {"name": name, "model": a.model, "strategy": a.strategy, "adapter": a.adapter, "n": len(res),
               "unparsed": int(res.pred.isna().sum())}
    if a.shots_model:
        summary["shots_model"] = a.shots_model
    if "gold" in res:
        summary["accuracy"] = round(float((res.pred == res.gold).mean()), 4)
    (folder / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf8")
    partial.unlink(missing_ok=True)
    print(summary)


if __name__ == "__main__":
    main()
