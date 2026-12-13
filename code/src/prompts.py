"""Prompting strategies. Each one returns chat messages; KIND says how to read the output."""
import json
import re

from data import RESULTS

FORMAT = ("Ціле число пиши без пробілів, десятковий дріб через кому, звичайний дріб як a/b у нескоротному вигляді. "
          "Не пиши одиниці вимірювання.")
DIRECT = "Розв'яжи задачу. Не пиши пояснень, дай лише один рядок у форматі «Відповідь: <число>». " + FORMAT
COT = ("Розв'яжи задачу крок за кроком: коротко запиши кожну дію та її результат. "
       "Останній рядок має бути у форматі «Відповідь: <число>». " + FORMAT)
PLAN = ("Спочатку напиши короткий план розв'язання (1-3 пункти) без обчислень. Потім виконай план крок за кроком, "
        "а наприкінці перевір результат. Останній рядок має бути у форматі «Відповідь: <число>». " + FORMAT)
TOOL = ("Розв'яжи задачу, написавши коротку програму на Python, яку виконає точний калькулятор. "
        "Сам нічого не обчислюй: записуй у програму числа з умови та дії над ними.\n"
        "Правила:\n"
        "- результат запиши у змінну answer (одне число, без тексту);\n"
        "- десяткові дроби пиши з крапкою: 3,5 → 3.5;\n"
        "- «:» у задачі означає ділення, у програмі це /; ділення / точне, без похибок;\n"
        "- неповна частка це //, остача це %; можна використовувати math.gcd, math.lcm, round(x, -2), цикли;\n"
        "- виведи тільки один блок коду ```python ... ```, без пояснень.")

INSTRUCTION = {"direct": DIRECT, "cot": COT, "plan": PLAN, "tool": TOOL, "tool_fewshot": TOOL, "tool_knn": TOOL,
               "tool_sft": "Розв'яжи задачу програмою на Python. Результат запиши у змінну answer."}
KIND = {k: "tool" if k.startswith("tool") else "text" for k in INSTRUCTION}
MAX_NEW_TOKENS = {"direct": 24, "cot": 400, "plan": 512, "tool": 128, "tool_fewshot": 128, "tool_knn": 128,
                  "tool_sft": 128}
N_SHOTS = 3


def question(row):
    return f"Тема: {row['skill_title']}\nЗадача: {row['statement']}"


def _trigrams(statement):
    """Character trigrams of the wording; numbers are masked, so only the type of problem matters."""
    text = re.sub(r"\d+(,\d+)?", "#", statement.lower())
    return {text[i:i + 3] for i in range(len(text) - 2)}


class NearestShots:
    """Retrieve the training problems of the same skill with the most similar wording."""

    def __init__(self, solved):
        self.bank = {}
        for s in sorted(solved, key=lambda s: (s["id"], len(s["solution"]), s["solution"])):
            self.bank.setdefault(s["skill"], {}).setdefault(s["id"], {**s, "grams": _trigrams(s["statement"])})

    def get(self, row):
        grams = _trigrams(row["statement"])
        near = sorted((e for i, e in self.bank.get(row["skill"], {}).items() if i != row["id"]),
                      key=lambda e: (-len(grams & e["grams"]) / len(grams | e["grams"]), e["id"]))
        return near[:N_SHOTS][::-1]  # the most similar example goes last, next to the question


class FixedShots:
    """The same examples for all problems of a skill."""

    def __init__(self, by_skill):
        self.by_skill = by_skill

    def get(self, row):
        return [e for e in self.by_skill.get(row["skill"], []) if e["id"] != row["id"]][:N_SHOTS]


def load_shots(strategy, model_key):
    """Programs written by the same model for the training part and verified (filter_solutions.py)."""
    if strategy == "tool_fewshot":
        return FixedShots(json.loads((RESULTS / f"shots_tool_{model_key}.json").read_text(encoding="utf8")))
    if strategy == "tool_knn":
        lines = (RESULTS / f"sft_tool_{model_key}.jsonl").read_text(encoding="utf8").splitlines()
        return NearestShots([json.loads(line) for line in lines])
    return None


def build_messages(row, strategy, shots=None):
    messages = []
    for ex in shots.get(row) if shots else []:
        messages += [{"role": "user", "content": question(ex)}, {"role": "assistant", "content": ex["solution"]}]
    messages.append({"role": "user", "content": question(row)})
    messages[0] = {"role": "user", "content": INSTRUCTION[strategy] + "\n\n" + messages[0]["content"]}
    return messages
