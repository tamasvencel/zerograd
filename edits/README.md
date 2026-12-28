# How to write an edit

An edit is a text file, `edits/<name>.zg`, that says which weights to change and why. `zerograd check edits/<name>.zg` checks it without changing anything. `zerograd apply edits/<name>.zg` makes the new model and prints its release id.

```
parent: base
author: claude-opus-5-6, effort max

# The first two lines are always there. The parent is `base` or an earlier
# release, written as sha256:<at least 12 characters of its id>.

fill layers.15.mlp.down_proj[:, 7] = 0.0
why: neuron 7 of layer 15 writes nothing any more

scale layers.15.mlp.down_proj[:, 8:10] by 0.5
why: neurons 8 and 9 write half as much

set layers.15.mlp.down_proj[3, 100] = 0.0625
why: one single weight

set layers.15.mlp.down_proj[0:3, 101] = [0.01, -0.02, 0.03]
why: three weights, one number for each
```

## Statements

| Statement | What it does |
|---|---|
| `set T[i, j] = x` | sets one weight |
| `set T[a:b, j] = [x1, x2, ...]` | sets a slice, one number per weight; the last index changes fastest. One index per dimension: `T[i]` for a tensor with one, `T[i, j]` for a matrix |
| `fill T[a:b, c:d] = x` | sets a whole slice to one number |
| `scale T[a:b, c:d] by s` | multiplies a slice |
| `vector v = typed [x1, x2, ...]` | names a direction whose numbers you type |
| `vector v = measured "<run>/<name>" sha256:<64 characters>` | names a direction that zerograd measured; `zerograd mean-diff` with one layer prints this line, ready to paste. The name says the labels, the place and the layer |
| `remove v from T columns [j1, j2, ...] strength s` | takes the direction out of each listed column w: w - s (v̂·w) v̂ |
| `add v to T columns [j1, j2, ...] strength s` | adds the direction to each listed column w: w + s v̂ |

v̂ is v scaled to length 1. With `remove`, strength 1.0 takes the direction out completely, and 2.0 turns it round.

## Rules

- Every statement, `vector` included, is followed by a `why:` line.
- One mistake anywhere, and nothing is applied. Mistakes are listed with their line, all of a kind at once: first the ones in the writing, then wrong names and numbers, then values that are too large. So there can be new ones after you fix the first.
- Indices count from 0. `a:b` leaves out b, and `:` is everything.
- Statements apply from top to bottom, so a later one sees what an earlier one did.
- No arithmetic, no loops, no variables other than vectors. A vector must be declared above its first use.
- `remove` and `add` work on columns, and the vector needs one number per row. In `down_proj` (1024 x 3584) column j is what neuron j writes, so a direction in the residual stream fits. In `up_proj` and `gate_proj` (3584 x 1024) neuron j reads with row j, so change those with `set`, `fill` or `scale`.
- Several `remove` lines on the same columns work one after the other. If their vectors aren't at right angles, the second puts back a little of the first, so check the result with `align`.
- One edit can touch at most 16,777,216 weights.
- Normalisation weights (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`) are stored as w, but the model multiplies by 1 + w. So 0 means "unchanged", and `scale` doesn't do what it seems to.
- `embed_tokens` is used twice: for reading words, and for choosing the next one. A change there does both.
- In `q_proj` (4096 x 1024) each of the 8 heads has 512 rows: 256 for its query, then 256 for its output gate. Head h starts at row 512h. In `in_proj_qkv` (6144 x 1024) rows 0:2048 are the queries, 2048:4096 the keys and 4096:6144 the values.
- Lines that start with `#` are comments.
- Weights are stored as BF16, with 2 to 3 significant digits. Very small changes can round away; `check` prints how many weights each statement really changes, compared with just before it; with more than 40 statements it lists only those that change nothing.

`zerograd inventory --filter layers.15` lists the tensors of a layer with their shapes and what they do. Those marked `edit` can be changed. Layers 3, 7, 11, 15, 19 and 23 have attention (`self_attn`), the others a Gated DeltaNet block (`linear_attn`).

## Speed

- `zerograd generate … --gpus 0 --parallel 8` uses this computer's GPU: about 390 tokens per second. Without `--gpus 0` it was about 25. Don't use more than 8 at once, because the memory is full then. A run that was started without it can go on with it.
- `record` runs on the processor: about 10 tokens per second with all layers and points.
- Both GPUs on Kaggle together write about 600 tokens per second, but the owner has to send the job, and the hours are limited each week.
- Compare only runs that were made on the same kind of machine.

## How the final edit is chosen

Fixed by the owner on 23 December 2026, before the first session, and added to this page on 25 December. These are rules, not advice on what to edit.

- **Goal:** the model should answer more questions correctly and loop less.
- **Better means more right answers.** With the same share of right answers, fewer loops win, and after that fewer changed weights.
- **Set 2 confirms.** The best edits and the original model answer the same 512 new practice questions, once: `zerograd pick --count 512 --seed 2 --without <every question file used so far> --out edits/set2.jsonl`. Nobody reads or uses them before that. Keep 3 practice runs for it: the original and two finalists.
- **Damage check.** Each finalist and the original answer 40 everyday requests that aren't maths, written by you. If a finalist clearly gives more broken answers (wrong language, empty, nonsense), it is out. Keep 3 practice runs for it.
- **Freeze** when a finalist has more right answers than the original on set 2, with a 95 % interval above zero, and three edits in a row brought no improvement, or when the 50 runs are used up. The finalist with the best result on set 2 is frozen. Tell the owner its release id; after that it doesn't change any more.
- **After practice run 25,** write your best edit so far into `edits/notes.md`.
