# Generating on Kaggle: trial and speed (2026-12-22)

Everything ran on 2 x T4 with the original model in F32, on everyday questions of our own.

## Trial of the whole path

| Step | Result |
|---|---|
| Generate 48 answers, stop after 4 minutes | stopped on time with 6 finished answers |
| Resume, with the earlier answers sent through the private dataset | the 6 came back unchanged, 12 were added, none twice |
| Label the 18 answers and record them | 40,614 tokens; the number of positions per label is right |

The other 30 answers were left out: at the speed of that day they would only have cost GPU time. Recording all layers and points reads about 650 tokens per second on one GPU.

Two mistakes in `kaggle/job.py` showed up only here. It could not read Kaggle's answer when a version warning came first, and it looked for the dataset's "private" setting in the wrong place, so it refused to continue. Both are fixed, and the tests now use Kaggle's real answer formats.

## Why generating was slow, and the fix

The trial made about 260 tokens per second on both GPUs together. The plan had assumed 890, which was measured in F16 and without picking tokens.

llama-server picks each token on one processor thread. For the presence penalty it looks up all 248,320 vocabulary entries, for one answer after the other, while the GPU waits. It can also do this on the GPU (`backend_sampling`, still experimental in llama.cpp). The penalty's look-back window also has to be no longer than an answer with its question, because the GPU version always processes the full window.

Tokens per second, both GPUs together, measured with `kaggle/speed-check`:

| Setup | Short texts | After 16,463 tokens |
|---|---|---|
| Processor, 16 answers per GPU (before) | 266 | not measured |
| Processor, two servers of 8 per GPU | 383 | not measured |
| GPU, 16 answers, window of 262,144 | 316 | not measured |
| GPU, 16 answers, window of 40,960 | 631 | not measured |
| **GPU, 24 answers, window of 33,792** | **797** | **584** |
| GPU, two servers of 10 per GPU, window of 33,792 | 501 | 411 |

These are single runs. The second to fourth rows add up each answer's own speed; the others count only the time in which all answers were being written.

**Do both ways pick the same tokens?** Yes, in every answer compared: 8 answers of 500 tokens on the T4s, in each of the two runs, and 2 answers of 200 tokens on the laptop, with the same seeds and one answer at a time.

From now on zerograd always picks tokens this way, with a window of exactly the space each answer has. Kaggle jobs use 24 answers per GPU, which takes 13.1 of about 15 GB.
