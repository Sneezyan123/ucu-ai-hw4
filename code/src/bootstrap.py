"""Let the allowed model solve the TRAINING part, keep only solutions whose answer is correct.

No other model is involved. The verified solutions are used as few-shot examples and as SFT data
(self-distillation / STaR, Zelikman et al., 2022).

  python src/bootstrap.py --model mamay --strategy tool --samples 4
"""
import argparse
import ast
import json
import re
from collections import defaultdict

from data import RESULTS, load_split
from evaluate import read_answer
from prompts import KIND, MAX_NEW_TOKENS, N_SHOTS, build_messages, load_shots
from tool import extract_code


def is_real_program(code):
    """Reject programs that only state a number, i.e. mental arithmetic that happened to be right."""
    return any(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(ast.parse(code)))


def clean(text, kind):
    """Store programs without comments, in one uniform code block."""
    if kind == "text":
        return text.strip()
    return f"```python\n{ast.unparse(ast.parse(extract_code(text)))}\n```"


def pick_shots(solved):
    """Up to N_SHOTS short solutions per skill, with different wordings of the problem."""
    shots, seen = defaultdict(list), defaultdict(set)
    for s in sorted(solved, key=lambda s: (len(s["solution"]), s["id"])):
        pattern = re.sub(r"\d+(,\d+)?", "N", s["statement"])
        if pattern not in seen[s["skill"]] and len(shots[s["skill"]]) < N_SHOTS:
            seen[s["skill"]].add(pattern)
            shots[s["skill"]].append(s)
    used = {s["id"] for v in shots.values() for s in v}
    for s in sorted(solved, key=lambda s: (len(s["solution"]), s["id"])):  # skills with few wordings
        if len(shots[s["skill"]]) < N_SHOTS and s["id"] not in used:
            used.add(s["id"])
            shots[s["skill"]].append(s)
    return shots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gemma", "mamay"], required=True)
    p.add_argument("--strategy", choices=list(KIND), default="tool")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--per-skill", type=int, help="only this many training problems per skill")
    p.add_argument("--unsolved-only", action="store_true", help="skip problems already in sft_tool_<model>.jsonl")
    p.add_argument("--token-budget", type=int, default=9000)
    a = p.parse_args()

    import torch
    from modeling import generate, load
    torch.manual_seed(0)
    kind, train = KIND[a.strategy], load_split()[0]
    if a.per_skill:
        train = train.groupby("skill").head(a.per_skill)
    if a.unsolved_only:
        lines = (RESULTS / f"sft_tool_{a.model}.jsonl").read_text(encoding="utf8").splitlines()
        train = train[~train.id.isin({json.loads(line)["id"] for line in lines})]
    rows = train.to_dict("records")
    shots = load_shots(a.strategy, a.model)
    model, tok = load(a.model)
    outs = generate(model, tok, [build_messages(r, a.strategy, shots) for r in rows], MAX_NEW_TOKENS[a.strategy],
                    a.token_budget, a.temperature if a.samples > 1 else 0.0, a.samples)

    solved, hits = [], defaultdict(list)
    for r, texts in zip(rows, outs):
        good = {}
        for t in texts:
            ok = read_answer(t, kind)[0] == r["answer"]
            hits[r["skill"]].append(ok)
            if ok and (kind == "text" or is_real_program(extract_code(t))):
                good[clean(t, kind)] = None
        solved += [{"id": r["id"], "skill": r["skill"], "skill_title": r["skill_title"], "statement": r["statement"],
                    "solution": s, "teacher": a.model} for s in good]
    with open(RESULTS / f"solved_{a.strategy}_{a.model}.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in solved)
    if not a.strategy.endswith("fewshot"):
        (RESULTS / f"shots_{kind}_{a.model}.json").write_text(
            json.dumps(pick_shots(solved), ensure_ascii=False, indent=1), encoding="utf8")
    total = [h for v in hits.values() for h in v]
    print(f"sample accuracy {sum(total) / len(total):.3f}, problems solved "
          f"{len({s['id'] for s in solved})}/{len(rows)}, distinct solutions {len(solved)}")
    print("weakest skills:", sorted((round(sum(v) / len(v), 2), k) for k, v in hits.items())[:8])


if __name__ == "__main__":
    main()
