# Spike S4: conversion round trip

Date: 2026-12-19. Plan 1, Task 11.

**Question:** does a weight edit made by `zerograd apply` survive conversion
to GGUF, so that llama.cpp runs the edited model?

**Answer:** yes, bit for bit, in BF16 and in F32, and llama.cpp runs the
edited model as faithfully as the official code does. **Laptop format: F32**
(Step 5, finished 2026-12-20).

## Setup

- llama.cpp source: release b12388, commit
  `1c2adc75f619d05efc5d49ce08eaaa96272ebfa2`. This is the version
  `llama-cpp-sys-4` 0.12.0 bundles (Task 2). It is in `third_party/llama.cpp/`,
  which git ignores.
- Python: `tools/.venv`, with
  `third_party/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`
  installed. That gave torch 2.11.0+cpu, transformers 4.57.6 and numpy 2.5.5.
  The `gguf` package is llama.cpp's own copy (`gguf-py`), at the same commit.

## Test edit

`edits/s4-roundtrip.zg` zeroes column 7 of layer 15's `down_proj` and sets
(3, 100) to 0.0625.

```
cargo run --release -p zerograd -- apply edits/s4-roundtrip.zg
```

- Release id:
  `sha256:16fe4690ef1bdd52faa5d5c80594f3e88d536b11064493294a5e16030579f725`
  (short `16fe4690ef1b`). **Task 12 rebuilds this release on Kaggle.**
- Label: `typed`. Changed weights: 1,025, which is 1,024 in column 7 plus 1 at
  (3, 100). No element already had its new value.
- Built model: `models/built/16fe4690ef1b/`. Its safetensors file is
  `sha256:f885fc9d3acb0ff73da3d9b44e50ea079de0c27465226c3f9f3c96d9b428d3ce`.

## Conversion commands

These are run from the repository root. `models/base` is the base folder, and
`models/built/16fe4690ef1b` is the edited one.

```
tools/.venv/Scripts/python third_party/llama.cpp/convert_hf_to_gguf.py models/base --outtype bf16 --outfile models/gguf/base-bf16.gguf
tools/.venv/Scripts/python third_party/llama.cpp/convert_hf_to_gguf.py models/base --outtype f32  --outfile models/gguf/base-f32.gguf
tools/.venv/Scripts/python third_party/llama.cpp/convert_hf_to_gguf.py models/base --outtype f16  --outfile models/gguf/base-f16.gguf
tools/.venv/Scripts/python third_party/llama.cpp/convert_hf_to_gguf.py models/built/16fe4690ef1b --outtype bf16 --outfile models/gguf/s4-bf16.gguf
tools/.venv/Scripts/python third_party/llama.cpp/convert_hf_to_gguf.py models/built/16fe4690ef1b --outtype f32  --outfile models/gguf/s4-f32.gguf
```

Each conversion took 14–26 s on the laptop and wrote 299 tensors. The vision
tower is not part of the text GGUF. The logs are in `third_party/convert-*.log`.

| File | Bytes |
|---|---|
| base-bf16.gguf | 1,557,660,640 |
| base-f16.gguf | 1,557,660,640 |
| base-f32.gguf | 3,102,344,160 |
| s4-bf16.gguf | 1,557,660,704 |
| s4-f32.gguf | 3,102,344,224 |

- The s4 files are 64 bytes larger than the base files because of the
  `general.name` metadata, which comes from the folder name. The tensor data is
  the same size.
- Our BF16 file is 1.558 GB, and the unsloth BF16 file used in Task 2 is
  1.517 GB. The difference is probably which small tensors each converter keeps
  in F32. It doesn't matter, because from now on we only use our own files.

### Warnings (in every conversion)

1. `model type qwen3_5 ... Transformers does not recognize this architecture`,
   followed by `Trying to load config.json instead`. Transformers 4.57.6 is
   older than Qwen3.5. The converter reads `config.json` directly instead, and
   the conversion finished. To check in Task 4: whether anything read from the
   config differs from the official model.
2. `Unknown RoPE type: default`. The converter didn't recognise the RoPE type
   string. Task 4's comparison with the official code will show whether this
   changes the output. If the logits match, it is harmless.

## Tensor check (Step 4)

```
tools/.venv/Scripts/python tools/gguf/check_tensor.py models/gguf/s4-bf16.gguf blk.15.ffn_down.weight --diff models/gguf/base-bf16.gguf
tools/.venv/Scripts/python tools/gguf/check_tensor.py models/gguf/s4-f32.gguf  blk.15.ffn_down.weight --diff models/gguf/base-f32.gguf
```

| | BF16 | F32 |
|---|---|---|
| stored shape (ne) | [3584, 1024] | [3584, 1024] |
| column 7, rows 0–3 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| column 7 all zero | yes | yes |
| (3, 100) | 0.0625 | 0.0625 |
| elements that differ from base | **1,025** | **1,025** |
| columns they are in | 7, 100 | 7, 100 |

In the base file, column 7 holds non-zero values (rows 0–3: 0.00194, 0.00290,
0.00610, 0.00319) and (3, 100) = −0.00638. So the check would catch an edit that
was lost.

**Result:** the edit survives conversion exactly. The differing elements are
exactly the ones the patch changed, no more and no fewer. This also confirms
the index mapping: element (r, c) of `down_proj` is flat index `r · 3584 + c`
in both formats.

- `check_tensor.py` is slow. It took about 5 minutes per file because
  `GGUFReader` parses all the metadata (including the 248k-token vocabulary)
  in Python. That is acceptable for a one-off check. If we need it often, we
  can read the single tensor's bytes from its offset instead.

## Edited model vs the official code, and the laptop format (Step 5)

Done 2026-12-20, with `dump_reference.py` and `compare` (see
`spikes/s1-llama/RESULT.md`, section S3).

**Reference for the edited model.** The laptop has too little free RAM for
float32 transformers, so this ran on Kaggle (CPU). Rather than upload the
1.7 GB built model, the job downloads the base at the pinned revision and
rebuilds release `16fe4690ef1b` from its 12 KB patch with
`tools/reference/apply_patch.py`. That script checks every old value and then
the release's model-file fingerprint. Its log says: `1025 weights written,
model files match the release fingerprints`. The same check passed on the
laptop in 4 s.

```
tools/.venv/Scripts/python tools/reference/kaggle_push.py --name s4 --model Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --release releases/16fe4690ef1b
```

**Comparisons** (20 prompts; the full tables are in the `compare-*.txt` files
in this folder):

| GGUF | reference | top-1 match | largest abs dlogit | h3 rel | h15 rel | h19 rel | h15 lowest cos |
|---|---|---|---|---|---|---|---|
| base-bf16 | base | 20/20 | 0.138 | 4.9e-3 | 7.9e-3 | 6.4e-3 | 0.999704 |
| base-f32 | base | 20/20 | 0.0044 | 1.1e-4 | 4.6e-4 | 3.4e-4 | 0.999999 |
| s4-bf16 | s4 | 20/20 | 0.143 | 4.9e-3 | 7.9e-3 | 6.5e-3 | 0.999704 |
| s4-f32 | s4 | 20/20 | 0.0040 | 1.1e-4 | 4.6e-4 | 3.4e-4 | 0.999999 |
| *s4-bf16* | *base (wrong model)* | 20/20 | 0.228 | 4.9e-3 | **2.4e-2** | **2.1e-2** | 0.997166 |
| *s4-f32* | *base (wrong model)* | 20/20 | 0.207 | 1.1e-4 | **2.3e-2** | **2.1e-2** | 0.997171 |

- The edited GGUFs match the edited reference exactly as closely as the base
  GGUFs match the base reference. So the edit survives conversion, and
  llama.cpp computes the edited model correctly.
- The last two rows are a control. Against the wrong reference, layer 3 (before
  the edit) is unchanged, while layers 15 and 19 (from the edit on) are off by
  2e-2. In F32 that is 50 times the noise. In BF16 it is only 3 times, because
  BF16's own arithmetic noise (7.9e-3) is not far below the effect of a
  1,025-weight edit.
- The tokenizer matched on all 20 prompts in every run.

**Laptop speed and memory** (`s1-llama`, 100 generated tokens, 12 threads):

| | BF16 | F32 |
|---|---|---|
| generation | 11.6 tok/s | 8.2 tok/s |
| prompt (20 tokens) | 15.9 tok/s | 13.0 tok/s |
| peak RAM | 1.58 GB | 3.01 GB |

**Choice: F32.** The plan's rule is "F32 if it is clearly closer and fits in
RAM". It is 30 times closer at the logits and 17 times closer at layer 15, and
3.0 GB fits.
- The cost is 30 % slower generation. That matters little, because long runs
  go to Kaggle.
- The decisive reason: WSP work on the laptop means capturing activations and
  checking small edits. In BF16 the arithmetic noise is close to the size of
  the effects we will measure. In F32 it is 50 times smaller.
- If memory gets tight (the laptop often has under 2 GB free), BF16 still
  works, but checks then need the looser BF16 numbers above.
