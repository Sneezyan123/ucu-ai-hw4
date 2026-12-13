# HW4: Ukrainian school math with a small LLM

[Technical report](https://sneezyan123.github.io/ucu-ai-hw4/) · [Results by skill](skills.md)

Selected submission: `submissions/mamay_tool_knn.csv` (MamayLM without an adapter, 456/457 on validation).

[Published MamayLM LoRA adapter and model card](https://huggingface.co/Sneezyan123/mamay-math-ucu) (452/457 with the short prompt).

Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT v1.0 solve grade-5 problems. In the final pipeline the model writes a short
Python program and an exact calculator (`src/tool.py`) executes it; the calculator never sees the problem text.

## Files

| File | Purpose |
|---|---|
| `src/data.py` | fixed, skill-stratified 70/30 split of `train.csv` (seed 42) |
| `src/prompts.py` | all prompting strategies |
| `src/tool.py`, `src/test_tool.py` | calculator tool, answer normalisation, tests |
| `src/modeling.py` | 4-bit loading for a 4 GB GPU, batched generation |
| `src/evaluate.py` | one model + strategy on validation or test |
| `src/bootstrap.py`, `src/filter_solutions.py` | the model solves the training part; wrong and accidentally right programs are removed |
| `src/train_lora.py` | QLoRA SFT |
| `src/summarize.py` | result tables in `results/` |
| `src/make_submission.py` | valid Kaggle file (no upload) |
| `src/publish_hf.py` | model card; upload only with `--push` |

## Run

Python 3.12, NVIDIA GPU with at least 4 GB. Put `train.csv`, `test.csv`, `sample_submission.csv` in this `code` directory and run all commands here. The original data and test predictions are excluded from the repository. The results folder includes aggregate validation scores. Regenerating the examples can give slightly different results across hardware and library versions.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python src/test_tool.py

# self-generated training programs (training part only), two rounds
python src/bootstrap.py --model mamay --strategy tool --samples 2
python src/filter_solutions.py --model mamay
python src/bootstrap.py --model mamay --strategy tool_fewshot --unsolved-only --samples 2
python src/filter_solutions.py --model mamay

# selected run (uses results/sft_tool_mamay.jsonl from the previous step)
python src/evaluate.py --model mamay --strategy tool_knn --token-budget 8500
python src/evaluate.py --model mamay --strategy tool_knn --split test --token-budget 7900
python src/make_submission.py --run mamay_tool_knn --out submissions/mamay_tool_knn.csv

# separate fine-tuning experiment
python src/train_lora.py --model mamay --data results/sft_tool_mamay.jsonl --out outputs/mamay-tool-lora
python src/evaluate.py --model mamay --strategy tool_sft --adapter outputs/mamay-tool-lora --name mamay_tool_sft
python src/evaluate.py --model mamay --strategy tool_knn --adapter outputs/mamay-tool-lora --name mamay_tool_sft_knn --token-budget 8000

# paired validation with the same demonstrations for both models
python src/evaluate.py --model mamay --strategy tool --token-budget 8500
python src/evaluate.py --model mamay --strategy tool_fewshot --token-budget 8500
python src/evaluate.py --model gemma --strategy tool --token-budget 8000
python src/evaluate.py --model gemma --strategy tool_knn --shots-model mamay --token-budget 8000
python src/evaluate.py --model gemma --strategy tool_fewshot --shots-model mamay --token-budget 8000
python src/evaluate.py --model mamay --strategy tool_fewshot --adapter outputs/mamay-tool-lora --name mamay_tool_sft_fewshot --token-budget 8000
python src/vote.py --split val --runs mamay_tool_knn mamay_tool_sft_knn mamay_tool_sft --name mamay_vote3
python src/compare_models.py
python src/summarize.py
```

If the GPU runs out of memory, lower `--token-budget`.
`gemma` is loaded from `unsloth/gemma-3-4b-it`, an ungated mirror of `google/gemma-3-4b-it`.
