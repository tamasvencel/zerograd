# Can looping answers be stopped early?

Most answers of the original model run to the limit of 32,768 tokens, and generating them takes most of the GPU time. zerograd can stop an answer once it repeats itself (`--stop-loops`). That is only fair if such an answer would never have finished by itself. This check measures it.

## Rules, written before the run

- Questions: the 400 practice questions set aside for this (`data/practice/check.jsonl`, 200 from GSM8K and 200 from MATH), one answer each.
- Model: the original Qwen3.5-0.8B, F32, 24 answers at a time on each GPU, up to 32,768 tokens, MIT's sampling settings, no early stopping.
- A token counts as repeated if the 16 tokens ending with it already appeared, in the same order, earlier in the answer. An answer is flagged as a loop when enough of its last tokens are repeated:

| Rule | Last tokens looked at | Share that must be repeated |
|---|---|---|
| 0 | 2,048 | 90 % |
| 1 | 4,096 | 95 % |
| 2 | 8,192 | 99 % |

- A rule passes if fewer than 1 % of the answers it flags finish before the limit, and it flags at least 300 answers. With fewer, the check says nothing.
- The first rule that passes is used for all tests. If none passes, answers are not stopped early.
- Changed on 2026-12-22, before the run: 24 answers at a time instead of 16, and tokens are picked on the GPU. Both are for speed only ([m4-kaggle-speed.md](m4-kaggle-speed.md)).
- The check is repeated on every edited model before its final test, because an edited model may get out of loops that the original never leaves.

## Result (2026-12-23)

**The first rule passes. Answers that repeat themselves are stopped early in all tests.** Run `20261222-191811-generate-base`, 400 of 400 answers.

| | All | GSM8K questions | MATH questions |
|---|---|---|---|
| Answers | 400 | 200 | 200 |
| Finished by themselves | 40 | 29 | 11 |
| Flagged as a loop by rule 0 | 350 | 170 | 180 |
| **Flagged, but finished anyway** | **0** | 0 | 0 |
| At the limit without being flagged | 10 | 1 | 9 |
| Tokens written | 11,987,566 | 5,737,629 | 6,249,937 |
| Tokens with early stopping | 3,338,484 (28 %) | 1,400,356 | 1,938,128 |
| Loop noticed after, median | | 6,759 | 8,180 |
| Loop noticed after, middle 80 % | | 4,687 to 10,730 | 5,100 to 13,049 |

- None of 350 means that the true share is probably below 0.9 % (95 % confidence), just under the 1 % we allow.
- Rules 1 and 2 weren't needed, so zerograd didn't apply them.
- The columns per source were counted with a separate small script that follows the same rule; its totals agree with zerograd's.
- The run took two jobs, 7.8 GPU hours including the start-up. The first stopped at its time limit with 375 answers, at 456 tokens per second.
- The answers were scored as well, for orientation only: 9.8 % right (7.0 to 12.8 %) when only the text after the thinking counts.

This holds for the original model and for maths questions. IFEval's questions weren't checked: no practice questions exist for them.
