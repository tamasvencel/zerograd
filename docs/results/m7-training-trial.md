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

## Still to measure

A second trial of about ten minutes: the plain code against `fla` 0.6.2, at 2,048, 5,500, 8,000 and 10,000 tokens. It decides which code we use, the longest example we allow, and the final cost.
