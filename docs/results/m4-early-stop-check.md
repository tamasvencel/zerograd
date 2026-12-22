# Can looping answers be stopped early?

Most answers of the original model run to the limit of 32,768 tokens, and generating them takes most of the GPU time. zerograd can stop an answer once it repeats itself (`--stop-loops`). That is only fair if such an answer would never have finished by itself. This check measures it.

## Rules, written before the run

- Questions: the 400 practice questions set aside for this (`data/practice/check.jsonl`, 200 from GSM8K and 200 from MATH), one answer each.
- Model: the original Qwen3.5-0.8B, F32, 16 answers at a time on each GPU, up to 32,768 tokens, MIT's sampling settings, no early stopping.
- A token counts as repeated if the 16 tokens ending with it already appeared, in the same order, earlier in the answer. An answer is flagged as a loop when enough of its last tokens are repeated:

| Rule | Last tokens looked at | Share that must be repeated |
|---|---|---|
| 0 | 2,048 | 90 % |
| 1 | 4,096 | 95 % |
| 2 | 8,192 | 99 % |

- A rule passes if fewer than 1 % of the answers it flags finish before the limit, and it flags at least 300 answers. With fewer, the check says nothing.
- The first rule that passes is used for all tests. If none passes, answers are not stopped early.
- The check is repeated on every edited model before its final test, because an edited model may get out of loops that the original never leaves.
