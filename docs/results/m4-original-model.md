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

## GSM8K (2026-12-24)

**It doesn't match.** Run `20261223-205821-generate-base`, 2,638 of 2,638 answers.

| | Ours | 95 % interval | MIT | Inside |
|---|---|---|---|---|
| **Right, `final`** | **10.9 %** | 9.6 to 12.3 % | 13.8 % | **no** |
| Right, `whole` | 36.6 % | 34.4 to 38.8 % | 13.8 % | no |
| Loops or hits the limit | 88.9 % | 87.5 to 90.2 % | not reported | |

- 294 answers finished by themselves, 2,337 were stopped as loops, and 7 reached the limit without being noticed as a loop.
- An answer had 7,076 tokens on average with early stopping.
- It took two jobs, about 8 GPU hours with the start-up.

**What we know about the difference** (from counts only)

- **It isn't the checker.** Of the 294 finished answers, 287 are right. Our model finishes less often than MIT's number needs: 13.8 % right takes at least 13.8 % finished answers, unless unfinished ones were counted too. Ours finished 11.1 %.
- **It isn't one bad job.** The share of right answers is similar in all four quarters of the run (9.9 to 12.0 %).
- **Chance alone is unlikely.** MIT's number has an uncertainty of its own, probably about as large as ours. With both, the difference of 2.9 points is still larger than about 99 in 100 chance differences.
- **Early stopping explains half of it at most.** In the early-stop check, none of 170 stopped GSM8K answers would have finished. So the true share is probably below 1.8 %, which is worth at most 1.5 points here.

**Possible causes, not tested.** MIT doesn't say how it words the questions. We add the line that Qwen recommends for maths. And our presence penalty also counts the words of the question, while some other programs count only the answer. Both were written down in the plan before the first result.

**Decision (the owner, 2026-12-24):** we accept this difference and go on. The original, our edit and MIT's edited model are all tested here with the same settings, so comparing them stays fair. We can't say that we reproduced MIT's GSM8K number, and the write-up says so. The settings and the scoring stay as they are: `final` for maths, strict after the thinking for IFEval. If MIT's edited model also scores lower here than in MIT's post, we test the two possible causes.
