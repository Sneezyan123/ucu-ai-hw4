"""Create the model card from the saved results and (only with --push) upload the adapter to Hugging Face.

  python src/publish_hf.py --adapter outputs/mamay-tool-lora --run mamay_tool_sft               # card only
  python src/publish_hf.py --adapter outputs/mamay-tool-lora --run mamay_tool_sft --push --repo <user>/<name>
"""
import argparse
import json
from pathlib import Path

from data import RESULTS
from modeling import MODELS
from prompts import INSTRUCTION

CARD = """---
base_model: {base}
library_name: peft
pipeline_tag: text-generation
language: uk
license: gemma
tags: [lora, math, tool-use]
---
# LoRA adapter: grade-5 math in Ukrainian with a calculator tool

The model writes a short Python program; an exact calculator (`src/tool.py` in the homework repository) runs it.

- **Base model:** `{base}`
- **Training data:** {examples} programs written by `{base}` itself for the training part of the HW4 `train.csv`
  (two samples per problem, T=0.7) and kept only if the executed result equals the reference answer.
  No other model and no synthetic problems were used. Validation and test rows were not used.
- **Training setup:** QLoRA SFT, NF4, rank {rank}, alpha {alpha}, lr {lr}, {epochs} epochs, batch {batch}x{accum},
  loss on the program tokens only.
- **Validation accuracy** (fixed stratified split, n={n}): **{acc:.1%}**

Prompt (one user turn):

```
{prompt}

Тема: <skill_title>
Задача: <statement>
```
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--repo")
    p.add_argument("--push", action="store_true")
    a = p.parse_args()
    log = json.loads(Path(a.adapter, "train_log.json").read_text())
    val, t = json.loads((RESULTS / "val" / f"{a.run}.json").read_text(encoding="utf8")), log["args"]
    card = CARD.format(base=MODELS[t["model"]], examples=log["examples"], rank=t["rank"], alpha=2 * t["rank"],
                       lr=t["lr"], epochs=t["epochs"], batch=t["batch"], accum=t["accum"], n=val["n"],
                       acc=val["accuracy"], prompt=INSTRUCTION[t["strategy"]])
    Path(a.adapter, "README.md").write_text(card, encoding="utf8")
    print(f"model card written to {a.adapter}/README.md")
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.repo, exist_ok=True)
        api.upload_folder(repo_id=a.repo, folder_path=a.adapter)
        print(f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
