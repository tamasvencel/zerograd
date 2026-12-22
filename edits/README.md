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
| `set T[a:b, j] = [x1, x2, ...]` | sets a slice, one number per weight; the last index changes fastest |
| `fill T[a:b, c:d] = x` | sets a whole slice to one number |
| `scale T[a:b, c:d] by s` | multiplies a slice |
| `vector v = typed [x1, x2, ...]` | names a direction whose numbers you type |
| `vector v = measured "<run>/<name>" sha256:<64 characters>` | names a direction that zerograd measured; `zerograd mean-diff` with one layer prints this line, ready to paste |
| `remove v from T columns [j1, j2, ...] strength s` | takes the direction out of each listed column w: w - s (v̂·w) v̂ |
| `add v to T columns [j1, j2, ...] strength s` | adds the direction to each listed column w: w + s v̂ |

v̂ is v scaled to length 1. With `remove`, strength 1.0 takes the direction out completely, and 2.0 turns it round.

## Rules

- Every statement, `vector` included, is followed by a `why:` line.
- One mistake anywhere, and nothing is applied. All mistakes are listed with their line.
- Indices count from 0. `a:b` leaves out b, and `:` is everything.
- Statements apply from top to bottom, so a later one sees what an earlier one did.
- No arithmetic, no loops, no variables other than vectors. A vector must be declared above its first use.
- `remove` and `add` work on columns, and the vector needs one number per row. In `down_proj` (1024 x 3584) column j is what neuron j writes, so a direction in the residual stream fits. In `up_proj` and `gate_proj` (3584 x 1024) neuron j reads with row j, so change those with `set`, `fill` or `scale`.
- Lines that start with `#` are comments.
- Weights are stored as BF16, with about 3 significant digits. Very small changes can round away; `check` prints how many weights really change.

`zerograd inventory --filter layers.15` lists the tensors of a layer with their shapes and what they do. Those marked `edit` can be changed. Layers 3, 7, 11, 15, 19 and 23 have attention (`self_attn`), the others a Gated DeltaNet block (`linear_attn`).
