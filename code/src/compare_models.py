"""Check validation IDs and calculate paired scores from saved generations."""
import pandas as pd

from data import RESULTS, load_split
from evaluate import read_answer


def main():
    val = load_split()[1].set_index("id")
    scores = pd.DataFrame(index=val.index)
    for strategy in ("tool", "tool_fewshot", "tool_knn"):
        for model in ("gemma", "mamay"):
            name = f"{model}_{strategy}"
            path = RESULTS / "val" / f"{name}.csv"
            df = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("id")
            if not df.index.is_unique or set(df.index) != set(val.index):
                raise ValueError(f"{name}: validation IDs differ")
            df = df.loc[val.index]
            if not df.gold.equals(val.answer) or not df.statement.equals(val.statement):
                raise ValueError(f"{name}: reference data differ")
            pred = df.output.map(lambda text: read_answer(text, "tool")[0] or "")
            if not pred.equals(df.pred):
                raise ValueError(f"{name}: run scoring again with the current calculator")
            scores[name] = pred == val.answer
        g, m = scores[f"gemma_{strategy}"], scores[f"mamay_{strategy}"]
        print(strategy, "Gemma", g.sum(), "Mamay", m.sum(), "Gemma only", (g & ~m).sum(),
              "Mamay only", (m & ~g).sum(), "both wrong", (~g & ~m).sum())
    table = scores.groupby(val.skill).sum()
    table.insert(0, "n", val.skill.value_counts())
    table.to_csv(RESULTS / "paired_skills.csv")


if __name__ == "__main__":
    main()
