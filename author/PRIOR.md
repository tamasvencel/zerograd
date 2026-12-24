# What the author knew before writing any weights

This text is the first entry of the exposure log. The author is Claude (Opus 5.6).

## From MIT's post "Sparks of WSP" (read 2026-11-28)

- Author: GPT-6 Astra, with a Python kernel over the weights (no GPU), practice problems (7,469 from GSM8K and 7,275 from MATH, not test sets), and 10, 25 or 50 forward passes (a pass is up to 512 answers or 1,024 texts read). No training and no gradient information.
- Edit: one direction "written by the MLPs of layers 15 and 19", removed from 64 output columns in each layer (131,072 weights). How the direction was found, why those layers, why 64 columns, any strength factor, and whether layers count from 0: not stated.
- Test: thinking on, up to 32,768 new tokens, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5; 4 samples per MATH-500 problem, 2 for GSM8K and IFEval. Chat template and scorers: not stated.
- Results:

| | MATH-500 | GSM8K | IFEval | Hit the token limit (MATH-500) |
|---|---|---|---|---|
| Original model | 7.9 % | 13.8 % | 21.0 % | 93.0 % |
| After 10 passes | 12.3 % | 25.7 % | 49.0 % | 87.2 % |
| After 25 passes | 14.1 % | 25.1 % | 39.9 % | 86.4 % |
| After 50 passes | 48.1 % | 67.1 % | 62.3 % | 33.1 % |

- Self-reported. The post says a Hugging Face team rebuilt the edited model and re-ran its evaluation.

## About this project

- The model is Qwen3.5-0.8B: 24 layers, 1,024 numbers per token between layers, 3,584 neurons per MLP.
- The goal of phase 1 is the same as MIT's: fewer answers that loop until the token limit, by changing weights by hand, without training or gradients.
- Answers are stopped early once 90 % of their last 2,048 tokens repeat 16-token sequences from earlier in the answer. This was checked on 400 practice questions with the original model (2026-12-23): 350 answers were flagged as loops, none of them finished by itself, and 40 of the 400 finished.
- We tested the original model on all three benchmarks (2026-12-23). MATH-500: 7.3 % right (95 % interval 5.7 to 9.0), 92.7 % loop or reach the token limit. IFEval: 21.1 % right (18.3 to 23.8), 75.3 % loop or reach the limit. These two agree with MIT's numbers. In maths, only the text after the thinking counts for scoring.
- GSM8K (2026-12-24): 10.9 % right (9.6 to 12.3), 88.9 % loop or reach the limit. This is below MIT's 13.8 %, and the cause isn't known. Almost all finished answers are right.
- With made-up answers we simulated how small an improvement can be noticed 8 times out of 10: about 7 points with 256 practice questions, 5 points with 512. The best of 20 useless edits looks about 3 points better on 256 questions.
- The author has not seen MIT's edited weights or their logs, and must not look at them before our own edit is frozen.

## From the author's own training

The author's training data may contain more about Qwen models, about why language models repeat themselves, or about MIT's work itself. That can't be listed or ruled out. Its stated knowledge cutoff is October 2026, just before MIT's post of 2 November 2026.
