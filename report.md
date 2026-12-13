---
title: Homework 4 -- Solving fifth-grade math problems in Ukrainian
author: Artem Onyshchuk
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Why I tried worked examples

One problem asked for the numerator of 28/42 in its simplest form. MamayLM wrote `28 // 42`, so the calculator returned 0. The answer was 2. Without examples, MamayLM got only one of 17 problems on reducing fractions right. With three worked examples, it got all 17.

Would the same three examples work for every question on a topic, or would it help to pick them separately for each question?

## How I chose the examples

I set aside 30% of each skill in `train.csv` for validation (seed 42). I used the other 1,069 problems for training and examples. Every run used the same 457 validation questions. Answers had to match exactly, so `0.5` counted as wrong when the expected answer was `1/2`.

I borrowed the idea of learning from the model’s own correct solutions from STaR (Zelikman et al., 2022). I asked [MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) for two Python solutions per training problem and retried the ones it missed with examples. Even a faulty program can get the right answer by chance. Where possible, I tested each correct solution again with numbers from other training problems that had the same wording. This caught 75 faulty programs and left 1,641 solutions for 1,048 problems.

To find similar questions, I replaced numbers with `#` and split each question into overlapping groups of three characters. I ranked questions within the same skill by the fraction of distinct groups they shared (Jaccard similarity). I used the top three examples and put the closest one last, right before the question. I call this approach kNN.

## What worked

I ran both models in 4-bit mode with greedy decoding, the same Ukrainian instructions and the same pool of examples. Each model chose the operations and wrote a short Python program. My calculator (`src/tool.py`) saw only the code. It handled fractions exactly and rounded halves up.

| Examples in the prompt | Gemma-3-4B-it | MamayLM |
|:---|---:|---:|
| None | 349/457 (76.37%) | 391/457 (85.56%) |
| Three fixed examples per skill | 452/457 (98.91%) | 449/457 (98.25%) |
| Three closest examples (kNN) | 455/457 (99.56%) | 456/457 (99.78%) |

Part of Gemma’s early trouble came from the way it wrote Python. Without examples, 63 responses produced no number. In 54 of those cases, Gemma defined a function, which my calculator doesn’t allow. With fixed examples, every response produced a number and Gemma finished three problems ahead of MamayLM.

I checked why kNN gave MamayLM seven more correct answers. After I masked the numbers, 417 of the 457 questions matched the wording of a training example. MamayLM went from 411 to 417 correct on those questions. On the other 40, it went from 38 to 39. That leaves little evidence about how well the method handles unfamiliar wording.

I trained a [LoRA adapter for MamayLM](https://huggingface.co/Sneezyan123/mamay-math-ucu) on the 1,641 programs for two epochs using QLoRA (4-bit NF4, rank 16, alpha 32, learning rate 0.0001, effective batch size 16). It got 452 answers right with a short prompt alone, 451 with fixed examples and 456 with kNN. A majority vote across the two kNN runs and the adapter without examples gave exactly the same answers as the original MamayLM with kNN.

I chose MamayLM with kNN for `submissions/mamay_tool_knn.csv` because it matched the best score in one run without an adapter. Both models missed the same unit conversion. They used 100 metric centners per tonne instead of 10, turning 13 tonnes and 7 centners into 1,307 centners instead of 137. That was MamayLM’s only mistake. The [appendix](https://github.com/Sneezyan123/ucu-ai-hw4/blob/main/code/skills.md) covers all 29 skills.

## Reproducing my submission

I used Python 3.12 and an NVIDIA GPU. The [code README](https://github.com/Sneezyan123/ucu-ai-hw4/blob/main/code/README.md) covers setup and how to rebuild `results/sft_tool_mamay.jsonl`. I ran these commands from the `code` directory.

```bash
python src/evaluate.py --model mamay --strategy tool_knn --token-budget 8500
python src/evaluate.py --model mamay --strategy tool_knn --split test --token-budget 7900
python src/make_submission.py --run mamay_tool_knn --out submissions/mamay_tool_knn.csv
```

The file contains all 3,561 test IDs in the original order. One program produced no number, so I used the suggested fallback of `0` for that row.

Data and task description by Marta Sumyk and Oleksandr Kosovan, *Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026*, Kaggle, 2026.
