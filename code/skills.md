# Results by skill

[Back to the report](https://sneezyan123.github.io/ucu-ai-hw4/)

## MamayLM before and after fine-tuning

Each cell shows how many problems MamayLM got right out of the total for that skill. “Fixed” means I used the same three examples for the whole skill. The bold column shows the method I chose for my submission.

| Skill | No examples | Fixed | kNN | LoRA | LoRA + fixed | LoRA + kNN | Vote |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Mean (AVG) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Adding decimals (D-ADD) | 16/16 | 16/16 | **16/16** | 16/16 | 16/16 | 16/16 | 16/16 |
| Multiplying and dividing decimals by powers of ten (D-MUL10) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Subtracting decimals (D-SUB) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Equations with addition and subtraction (EQ-ADD-SUB) | 13/18 | 18/18 | **18/18** | 17/18 | 18/18 | 18/18 | 18/18 |
| Equations with multiplication and division (EQ-MUL) | 14/16 | 16/16 | **16/16** | 16/16 | 16/16 | 16/16 | 16/16 |
| Improper fractions and mixed numbers (F-MIXED) | 5/10 | 10/10 | **10/10** | 10/10 | 10/10 | 10/10 | 10/10 |
| Reducing fractions (F-REDUCE) | 1/17 | 17/17 | **17/17** | 17/17 | 17/17 | 17/17 | 17/17 |
| Area of rectangles and squares (G-AREA) | 1/5 | 5/5 | **5/5** | 5/5 | 5/5 | 5/5 | 5/5 |
| Perimeter of rectangles and squares (G-PERIM) | 4/4 | 4/4 | **4/4** | 4/4 | 4/4 | 4/4 | 4/4 |
| Volume of a rectangular prism (G-VOL) | 13/13 | 13/13 | **13/13** | 13/13 | 13/13 | 13/13 | 13/13 |
| Speed, time and distance (MOTION) | 18/18 | 16/18 | **18/18** | 18/18 | 17/18 | 18/18 | 18/18 |
| Multi-digit addition (N-ADD-MULTI) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Long division (N-DIV-MULTI) | 17/17 | 17/17 | **17/17** | 17/17 | 17/17 | 17/17 | 17/17 |
| Division with a remainder (N-DIVREM) | 17/17 | 17/17 | **17/17** | 17/17 | 17/17 | 17/17 | 17/17 |
| Divisibility tests (N-DIVTEST) | 16/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Greatest common divisor (N-GCD) | 15/15 | 15/15 | **15/15** | 15/15 | 15/15 | 15/15 | 15/15 |
| Least common multiple (N-LCM) | 13/13 | 13/13 | **13/13** | 13/13 | 13/13 | 13/13 | 13/13 |
| Multi-digit multiplication (N-MUL-MULTI) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Order of operations (N-ORDER) | 11/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Powers (N-POWER) | 12/13 | 13/13 | **13/13** | 12/13 | 13/13 | 13/13 | 13/13 |
| Rounding whole numbers (N-ROUND) | 11/18 | 15/18 | **18/18** | 18/18 | 15/18 | 18/18 | 18/18 |
| Multi-digit subtraction (N-SUB-MULTI) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Percentages (P-PCT) | 13/18 | 17/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Length conversions (U-LEN) | 15/17 | 16/17 | **17/17** | 17/17 | 16/17 | 17/17 | 17/17 |
| Mass conversions (U-MASS) | 9/17 | 16/17 | **16/17** | 14/17 | 16/17 | 16/17 | 16/17 |
| Time conversions (U-TIME) | 15/15 | 15/15 | **15/15** | 15/15 | 15/15 | 15/15 | 15/15 |
| One-step word problems (WORD-1) | 18/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| Two-step word problems (WORD-2) | 16/18 | 18/18 | **18/18** | 18/18 | 18/18 | 18/18 | 18/18 |
| **Total** | 391/457 | 449/457 | **456/457** | 452/457 | 451/457 | 456/457 | 456/457 |

## Gemma and MamayLM

Each pair of columns shows how many answers the two models got right with the same prompt. Both models used the calculator. Neither used a LoRA adapter.

| Skill | Total | Gemma, none | MamayLM, none | Gemma, fixed | MamayLM, fixed | Gemma, kNN | MamayLM, kNN |
|:---|---:|---:|---:|---:|---:|---:|---:|
| AVG | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| D-ADD | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| D-MUL10 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| D-SUB | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| EQ-ADD-SUB | 18 | 18 | 13 | 17 | 18 | 18 | 18 |
| EQ-MUL | 16 | 15 | 14 | 16 | 16 | 16 | 16 |
| F-MIXED | 10 | 0 | 5 | 10 | 10 | 10 | 10 |
| F-REDUCE | 17 | 4 | 1 | 17 | 17 | 17 | 17 |
| G-AREA | 5 | 5 | 1 | 5 | 5 | 5 | 5 |
| G-PERIM | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| G-VOL | 13 | 7 | 13 | 13 | 13 | 13 | 13 |
| MOTION | 18 | 18 | 18 | 18 | 16 | 18 | 18 |
| N-ADD-MULTI | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| N-DIV-MULTI | 17 | 17 | 17 | 17 | 17 | 17 | 17 |
| N-DIVREM | 17 | 10 | 17 | 17 | 17 | 17 | 17 |
| N-DIVTEST | 18 | 0 | 16 | 18 | 18 | 18 | 18 |
| N-GCD | 15 | 0 | 15 | 15 | 15 | 15 | 15 |
| N-LCM | 13 | 0 | 13 | 13 | 13 | 13 | 13 |
| N-MUL-MULTI | 18 | 17 | 18 | 18 | 18 | 18 | 18 |
| N-ORDER | 18 | 18 | 11 | 18 | 18 | 18 | 18 |
| N-POWER | 13 | 13 | 12 | 13 | 13 | 13 | 13 |
| N-ROUND | 18 | 8 | 11 | 16 | 15 | 18 | 18 |
| N-SUB-MULTI | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| P-PCT | 18 | 16 | 13 | 17 | 17 | 17 | 18 |
| U-LEN | 17 | 13 | 15 | 17 | 16 | 17 | 17 |
| U-MASS | 17 | 9 | 9 | 16 | 16 | 16 | 16 |
| U-TIME | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| WORD-1 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| WORD-2 | 18 | 18 | 16 | 18 | 18 | 18 | 18 |
| **Total** | 457 | 349 | 391 | 452 | 449 | 455 | 456 |
