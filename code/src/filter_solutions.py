"""Remove programs that got the right answer for the wrong reason, then pick few-shot examples.

A program is transplanted to every other TRAINING problem with the same wording: the numbers of the
statement are replaced inside the program, and the result must equal that problem's answer. E.g.
`round(n // 1000) * 1000` (truncation) is right for 16299 but fails for 1582.

  python src/filter_solutions.py --model mamay
"""
import argparse
import ast
import json
import re
from collections import defaultdict

from bootstrap import pick_shots
from data import RESULTS, load_split
from tool import extract_code, run_program

NUMBER = re.compile(r"\d+(?:,\d+)?")


def numbers(statement):
    return [float(x.replace(",", ".")) if "," in x else int(x) for x in NUMBER.findall(statement)]


class _Swap(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Constant(self, node):
        return ast.Constant(self.mapping.get(node.value, node.value)) if type(node.value) in (int, float) else node


def transplant(code, source, target):
    """The same program with the numbers of another problem; None if numbers cannot be matched uniquely."""
    old, new = numbers(source), numbers(target)
    if len(set(old)) != len(old):
        return None
    return ast.unparse(_Swap(dict(zip(old, new))).visit(ast.parse(code)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gemma", "mamay"], required=True)
    a = p.parse_args()
    siblings = defaultdict(list)
    for r in load_split()[0].to_dict("records"):
        siblings[NUMBER.sub("N", r["statement"])].append(r)

    merged = {}
    for path in sorted(RESULTS.glob(f"solved_tool*_{a.model}.jsonl")):
        for line in path.read_text(encoding="utf8").splitlines():
            s = json.loads(line)
            merged[s["id"], s["solution"]] = s
    kept, dropped = [], defaultdict(int)
    for s in merged.values():
        code = extract_code(s["solution"])
        checks = [(transplant(code, s["statement"], r["statement"]), r["answer"])
                  for r in siblings[NUMBER.sub("N", s["statement"])] if r["id"] != s["id"]]
        if all(run_program(c)[0] == ans for c, ans in checks if c):
            kept.append(s)
        else:
            dropped[s["skill"]] += 1
    with open(RESULTS / f"sft_tool_{a.model}.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in kept)
    (RESULTS / f"shots_tool_{a.model}.json").write_text(
        json.dumps(pick_shots(kept), ensure_ascii=False, indent=1), encoding="utf8")
    print(f"kept {len(kept)}/{len(merged)} programs for {len({s['id'] for s in kept})} problems")
    print("dropped per skill:", dict(dropped))


if __name__ == "__main__":
    main()
