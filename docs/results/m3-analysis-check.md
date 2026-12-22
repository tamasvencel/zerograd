# The analysis commands on a question with a known answer

Before using the analysis commands on loops, they were tried on a question whose answer is known: what is different inside the model when it reads French instead of English? If the commands work, the direction they find should push French words up. Looping text was left out on purpose, so that nothing about loops was seen outside the exposure log.

- Texts: 20 everyday English sentences and the same 20 in French, alternating (`tools/reference/languages.jsonl`), written for this check.
- Model: the original Qwen3.5-0.8B, F32, on the laptop.

## Pass rules, written before the run

1. `mean-diff` French minus English, `residual`, layer 23: the two halves of the texts agree with a cosine above 0.5.
2. `lens` of that vector: at least 10 of the 20 words pushed up most are French words or word pieces, and at most 2 of the 20 pushed down most are. Pieces that fit both languages count for neither.
3. The sum check inside `contrib` passes at every layer.
4. The largest rise along that vector in `contrib --layer 0-23` is reported as it is, with no pass rule.

## Result (2026-12-22): passed

The recording took 42 seconds: 40 texts, 457 tokens (218 English, 239 French), all layers and points.

| Rule | Result |
|---|---|
| 1. The halves agree above 0.5 | **0.974** at layer 23 (0.83 to 0.97 over all layers) |
| 2. At least 10 of the top 20 words are French, at most 2 of the bottom 20 | **20 of 20**, and **0 of 20** |
| 3. The neuron sums match at every layer | yes |
| 4. Where the direction rises most | layer 23's MLP: +3.97 of 7.67 in total |

Pushed up most: été, bien, moins, avec, aussi, maintenant, autre, peu, même, dés, donc, depuis, alors, devant, étant, ayant, pré, être, très, leur. Counting *dés* and *pré*, which can also be word pieces.

Pushed down most: every, nearly, almost, early, scattered, turning, legally, that, next, weather, there, above, turned, which, enough, completely, another, carefully, such, halfway.

In layer 23's MLP, 64 of the 3,584 neurons make up 80 % of its part.

## What this taught us about the tools

- **`lens` scores are not a measure of meaning.** This clear direction scores at most 5.8, and random vectors reach about 5. The shared theme of the words is what counts. The output used to suggest otherwise, and now says so.
- **`lens` is only useful near the end of the model.** The same difference taken at layer 12 agrees between halves (0.90), but its word list is noise.
- **A direction belongs to its layer.** The directions at layers 12 and 23 are unrelated (cosine 0.04, chance is 0.03).
- **The halves agreeing is not enough on its own.** The texts are translations of each other, so any steady difference between the two sets shows up in both halves, not only language.

## Errors it found

- `brief` showed "limit null tokens" for real runs. The tests had used another name for that setting; they now build runs with the real code.
- `compare` said "every answer looped" when answers had only reached a short token limit. It now says that no answer finished.

## Time and length

All commands ran on the original model or on one edited model.

| Command | Time | Lines |
|---|---|---|
| `mean-diff`, 24 layers | 0.2 s | 27 |
| `mean-diff`, one layer | 0.1 s | 6 |
| `contrib`, 24 layers | 0.9 s | 28 |
| `contrib`, one layer | 0.1 s | 26 |
| `align`, `inspect` (one MLP matrix) | 0.1 s | 4 to 10 |
| `lens` | 0.6 to 0.9 s | 23 |
| `similar`, `compare`, `brief` (small runs) | under 0.1 s | 2 to 14 |

`compare` ran on two real but tiny runs (4 questions, 60 tokens), which only shows that it works, not anything about the models.
