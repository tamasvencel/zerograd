# Spike S4: conversion round trip

Date: 2026-12-19. Plan 1, Task 11.

**Question:** does a weight edit made by `zerograd apply` survive conversion
to GGUF, so that llama.cpp runs the edited model?

**Answer:** yes, bit for bit, in BF16 and in F32. Steps 1–4 and 6 are done.
Step 5 (the check against the official code, and the choice of laptop format)
waits for Tasks 3 and 4.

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

## Laptop format (Step 5): pending

Step 5 needs `dump_reference.py` (Task 3) and `compare` (Task 4), which run on
Kaggle. Then:

1. `dump_reference.py --model models/built/16fe4690ef1b --out reference/s4`.
2. `compare` s4-bf16.gguf against `reference/s4`. It should match as well as
   the base does.
3. `compare` base-f32.gguf against `reference/base`. Choose F32 if it is
   clearly closer and fits in RAM (3.1 GB file; the laptop has 16 GB),
   otherwise BF16.

The choice and the numbers will be added here.
