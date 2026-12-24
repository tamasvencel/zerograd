# The original model on the three benchmarks

Before changing any weights, we test the original Qwen3.5-0.8B the way MIT did. If we get the same numbers, our tests measure the same thing.

## Rules, written before the run

- All questions of each benchmark; 4 answers per question for MATH-500, 2 for GSM8K and IFEval.
- MIT's settings: thinking on, up to 32,768 tokens, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5. F32 weights, 24 answers at a time on each GPU.
- An answer that repeats itself is stopped early and counts as a loop ([why this is fair](m4-early-stop-check.md)).
- Maths answers can be scored in two ways: `final` looks only at the text after the thinking, `whole` at all of it. `final` is the first choice. For IFEval it is strict checking of the text after the thinking.
- A number matches if MIT's lies inside our 95 % interval. If the first choice matches, it is used for all models from then on.

## MATH-500 (2026-12-23)

**It matches.** Run `20261223-041247-generate-base`, 2,000 of 2,000 answers.

| | Ours | 95 % interval | MIT | Inside |
|---|---|---|---|---|
| **Right, `final`** | **7.3 %** | 5.7 to 9.0 % | 7.9 % | yes |
| Right, `whole` | 22.6 % | 20.0 to 25.4 % | 7.9 % | no |
| **Loops or hits the limit** | **92.7 %** | 91.0 to 94.3 % | 93.0 % | yes |

- 146 answers finished by themselves, 1,796 were stopped as loops, and 58 reached the limit without being noticed as a loop.
- An answer had 9,480 tokens on average with early stopping.
- In `whole`, one answer took the checker too long and counts as wrong. In `final` there was no such case.
- It took two jobs, about 9 GPU hours with the start-up. The first stopped at its time limit with 1,804 answers; the second wrote the other 196.


## IFEval (2026-12-23)

**It matches.** Run `20261223-175227-generate-base`, 1,082 of 1,082 answers.

| | Ours | 95 % interval | MIT | Inside |
|---|---|---|---|---|
| **Right, strict, after the thinking** | **21.1 %** | 18.3 to 23.8 % | 21.0 % | yes |
| Right, loose, after the thinking | 21.7 % | 18.9 to 24.5 % | 21.0 % | yes |
| Right, strict, whole text | 25.9 % | 22.3 to 29.5 % | 21.0 % | no |
| Right, loose, whole text | 26.1 % | 22.5 to 29.7 % | 21.0 % | no |
| Loops or hits the limit | 75.3 % | 72.4 to 78.2 % | not reported | |

- 267 answers finished by themselves, 794 were stopped as loops, and 21 reached the limit without being noticed as a loop.
- An answer had 4,992 tokens on average with early stopping.
- The checker never failed.
- It took one job, about 3 GPU hours with the start-up.
