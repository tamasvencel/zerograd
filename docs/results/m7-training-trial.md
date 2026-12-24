# Can Kaggle's GPUs train this model?

Before comparing our hand edit with training, we check that a T4 can train Qwen3.5-0.8B at all, how fast, and with how much memory. The text is made up. As in the real training, only a small list of weights may change (64 columns of one matrix in the first layer, the most expensive case).

## First trial (2026-12-23)

**Yes, it can.** Each number is for one example on one T4, in F32.

| Example | Seconds per training step | Seconds for one look by the original | Peak memory |
|---|---|---|---|
| Loop start, 2,048 tokens | 3.1 | – | 3.6 GB |
| Loop start, 5,500 tokens | 11 to 12 | 4.3 | 7.2 GB |
| Loop start, 12,000 tokens | doesn't fit | – | more than the T4's 16 GB |
| Right answer, 5,500 tokens | 13 | – | 7.2 GB |

- The very first step took over three minutes and the first look by the original two, once per start of the program. Later ones don't.
- Versions: PyTorch 2.11.0 with CUDA 13.0, transformers 5.27.1, Tesla T4.

**What went wrong.** The trial was meant to compare the plain PyTorch code with the faster package `fla`. Both measurements gave bit-identical scores and the same speed. The reason: transformers downloads fast code from Hugging Face by itself when it can, and did so in both. So the table shows that downloaded code, and the plain code is not measured yet. Our programs now switch these downloads off, because a later training could silently get another version.

**Lengths of real examples.** In the early-stop check (practice questions), 350 answers looped. 75 % of the loops start within 8,000 tokens, 87 % within 10,000 and 95 % within 12,000.

## Second trial (2026-12-24)

With the downloads switched off, the two versions really differ. Seconds are for one training step on one example, without the first one.

| Example | Plain PyTorch | With `fla` 0.6.2 | Faster by | Peak memory |
|---|---|---|---|---|
| Loop start, 2,048 tokens | 3.3 | 2.8 | 1.2 times | 3.7 GB |
| Loop start, 5,500 tokens | 14.1 | 10.1 | 1.4 times | 7.2 GB |
| Loop start, 8,000 tokens | 27.3 | 16.4 | 1.7 times | 11.6 GB |
| Loop start, 10,000 tokens | doesn't fit | doesn't fit | | |
| Right answer, 8,000 tokens | 30.7 | 20.8 | 1.5 times | 11.6 GB |

- **Same results:** scores differ by at most 0.00004 (our limit is 0.02), and the gradients point the same way (cosine above 0.99999999).
- **Slow start:** with `fla`, the first look and the first step take almost nine minutes together, each time the program starts.

## What we decided

- **The plain code.** We had fixed that `fla` is only used if it is at least 1.5 times faster. For loops of real length it is about 1.5 times faster per step. With the slow start and the other work, a whole training is only about 1.15 times faster. That isn't worth another package that could change results.
- **Examples up to 8,000 tokens.** Longer ones don't fit safely. In the early-stop check, 260 of 350 loops and 34 of 39 right answers are short enough. So training doesn't see the loops that start late. That is a limit of the comparison.
- **One training on loops takes about 3.2 hours on one T4,** or 1.4 to 1.6 hours of a session with two side by side. The whole comparison should take 82 to 124 GPU hours.
