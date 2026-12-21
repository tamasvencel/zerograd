# Spike S1 — llama.cpp from Rust on the laptop: RESULT

Date: 2026-12-18. Machine: laptop (Windows 11, Intel Core 5 210H: 4 performance + 4 efficiency cores, 12 threads; 16 GB RAM). CPU only.

**Verdict: works with `llama-cpp-4`.** All of Steps 4–6 succeed. Two small Windows-only build bugs in the crate needed workarounds (below). The fallback `llama-cpp-2` was not needed.

## What Plan 1 asked for

| Item | Result |
|---|---|
| Crate and version | `llama-cpp-4` **0.12.0** and `llama-cpp-sys-4` **0.12.0**, both pinned with `=`; features `openmp`, `native`; default features off (no `mtmd`, `rpc`, `dynamic-link`) |
| **Pinned llama.cpp version** | **`1c2adc75f6` (build b12388)**, as bundled by `llama-cpp-sys-4` 0.12.0, plus the crate's own patches `0003-exact-speculative-state`, `0004-exact-decode-lifecycle-hooks`, `0005-fail-closed-eagle3-process` (speculative decoding and callback lifecycle; not the forward-pass maths) |
| Model used | `unsloth/Qwen3.5-0.8B-GGUF`, file `Qwen3.5-0.8B-BF16.gguf` (1,516,744,736 bytes), revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, in `models/gguf/`. Spike only; from Task 11 we convert our own. |
| Layer count, hidden size | `n_layer = 24`, `n_embd = 1024`, as expected |
| Prompt string, thinking on | `"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"`, no BOS token (`add_bos_token: false`), tokenized with special tokens parsed. Written by hand from `models/base/chat_template.jinja` (the `add_generation_prompt` + `enable_thinking` branch). Task 3 checks it against the official renderer (`chat_examples`). |
| Generation | Greedy, "What is 17 × 23?": a "Thinking Process:" section, then `</think>`, then `17 × 23 = 391`, ending on its own at 325 tokens. Correct. With Plan 1's 300-token budget the thinking had not closed yet (it was on its final check), so the budget is configurable (`S1_MAX_TOKENS`). |
| CPU speed (BF16) | Generation **11.3 tok/s** at 12 threads (10.7 in a second run; 9.8 at 8 threads; 8.9 at 4). Prompt 15–16 tok/s on a 20-token prompt. Before the `native` feature (SSE4.2 only): 3.0 tok/s. |
| Peak RAM | **1,578 MB** (peak working set; model 1.45 GB + compute buffer 496 MB at 512 context, memory-mapped weights) |
| Build time | First build about 1–2 minutes of llama.cpp compiling with Ninja (12 jobs), after the tools were in place. Rebuild of the C++ after a feature change: 45 s. Rust-only rebuilds: seconds. |

## Graph tensors at layer 15

Layer 15 is a gated full-attention layer. One forward pass has 1,431 graph nodes. These are the nodes whose names end in `-15`, in graph order, for an 11-token prompt (`ne` is ggml order: `ne0` first, so `[1024, 11]` means 11 rows of 1024):

```
norm-15                f32 [1024, 11, 1, 1]
attn_norm-15           f32 [1024, 11, 1, 1]
Qcur_full-15           f32 [4096, 11, 1, 1]   query + gate together (8 heads × 256 × 2)
Qcur_reshaped-15       f32 [256, 8, 11, 1]
norm-15                f32 [256, 8, 11, 1]
Qcur_normed-15         f32 [256, 8, 11, 1]
Qcur-15                f32 [256, 8, 11, 1]    after RoPE
Vcur-15                f32 [512, 11, 1, 1]
Vcur-15                f32 [256, 2, 11, 1]
Kcur-15                f32 [512, 11, 1, 1]
norm-15                f32 [256, 2, 11, 1]
Kcur_normed-15         f32 [256, 2, 11, 1]
Kcur-15                f32 [256, 2, 11, 1]
attn_pregate-15        f32 [2048, 11, 1, 1]
gate_reshaped-15       f32 [2048, 11, 1, 1]
gate_sigmoid-15        f32 [2048, 11, 1, 1]
attn_gated-15          f32 [2048, 11, 1, 1]
attn_output-15         f32 [1024, 11, 1, 1]
attn_residual-15       f32 [1024, 11, 1, 1]   residual stream after attention
norm-15                f32 [1024, 11, 1, 1]
attn_post_norm-15      f32 [1024, 11, 1, 1]   MLP input
ffn_gate-15            f32 [3584, 11, 1, 1]
ffn_up-15              f32 [3584, 11, 1, 1]
ffn_swiglu-15          f32 [3584, 11, 1, 1]   MLP neuron activations (what down_proj reads)
ffn_out-15             f32 [1024, 11, 1, 1]   MLP output (what down_proj writes)
l_out-15               f32 [1024, 11, 1, 1]   layer output = residual stream
```

**Names are not unique.** `norm-15` appears three times, and `Vcur-15` and `Kcur-15` twice each, with different shapes. Capturing by name alone is ambiguous for those. The ones we need most (`l_out`, `attn_residual`, `attn_post_norm`, `ffn_swiglu`, `ffn_out`) are unique. Plan 2 must freeze names *with their shapes*, or capture by the unique ones only.

## Capture

- **Listing names:** a raw `cb_eval` callback that records name, type and shape in the "ask" phase and answers "no", so it never copies data.
- **Reading values:** the crate's checked `TensorTransactions` API, with selector `TensorSelector::layer_output(15, 1024, 512, ReadOnly, retain = true)`.
  - Output: `l_out-15` has 11 rows × 1024, one row per prompt token, so every position is present at layer 15.
  - Last token, first 8 values: `[-0.3725281, -0.08141298, -0.1839782, 0.14501123, -0.041937463, 0.2006544, 0.25046268, 0.08036797]`.
  - L2 norm: **2.6528**.
  - Prompt: `chat_prompt("Hello")`.
- **Don't use `TensorCapture::all()`, the crate's older capture API.** It reads every node as f32 with only two dimensions, so it would misread F16/I32 nodes and flatten 3D ones. The checked API validates type and shape.

## Workarounds needed on Windows (all in this folder)

1. **libclang.** pip's `libclang` is version 18; MSVC 14.44's headers demand Clang 19+ (`STL1000`). bindgen only reads headers, so `BINDGEN_EXTRA_CLANG_ARGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` is enough.
2. **MSBuild vs `-jN`.** `llama-cpp-sys-4`'s build script always passes `-jN` to the build tool, and MSBuild rejects it. Fix: Ninja on PATH (the script then uses Ninja), run inside `vcvars64.bat` so Ninja finds `cl.exe`.
3. **Enum types (`vendor/llama-cpp-4`).** `src/fit.rs` matched an `i32` status against `u32` constants. On Windows bindgen makes those constants `i32`, so it didn't compile. Patched copy in `vendor/llama-cpp-4` (two lines, marked "zerograd patch"), used through `[patch.crates-io]`. Works on Linux too.
4. **Missing link library (`build.rs`).** With static linking the crate builds `cpp-httplib.lib` but doesn't link it. `build.rs` finds it under `%LOCALAPPDATA%\llcb\<hash>\` and links it, plus `crypt32` and `ws2_32`. Windows only; does nothing elsewhere.

The tools came from pip into `tools/.venv` (`cmake` 4.5.1, `ninja` 1.13.2, `libclang` 18.1.1), so no admin rights were needed. `build-windows.cmd` sets everything up and builds.

## Reproduce

```
cd spikes\s1-llama
build-windows.cmd
cd ..\..
spikes\s1-llama\target\release\s1-llama.exe models\gguf\Qwen3.5-0.8B-BF16.gguf
```
Environment knobs: `S1_THREADS` (default: all 12), `S1_MAX_TOKENS` (default 300).

## Notes for later tasks

- **Task 12 (Kaggle):**
  - On Linux, problems 1–4 should not occur (the `vendor` patch and `build.rs` are harmless there).
  - `llama-server` and `llama-batched-bench` must be built from llama.cpp **`1c2adc75f6`**.
  - Upstream doesn't have the crate's three patches. They touch speculative decoding and callback lifecycle, not the forward pass, but Task 12's CUDA-capture check covers this anyway.
- **Task 4 (`compare`):** compare `l_out-L` against Hugging Face `hidden_states[L+1]`, as planned. Layer 15 gives every prompt position, so all positions can be compared.
- **Laptop speed:**
  - At about 11 tok/s, the laptop is for development, captures and short checks.
  - Long generations belong on Kaggle, as the design says.
  - Task 11 chooses BF16 vs F32 for the laptop. F32 will likely be slower, since it reads twice the bytes.

## S3: llama.cpp vs the official Qwen code (2026-12-20)

**Verdict: llama.cpp computes Qwen3.5 correctly.** For all 20 prompts the tokenizer gives the official ids, and the top-1 token matches. Every layer agrees to a cosine of at least 0.9997 in BF16 and 0.999999 in F32. The converter's two warnings ("transformers does not recognize qwen3_5" and "Unknown RoPE type: default") are harmless.

- Tool: `src/bin/compare.rs`. Build with `build-windows.cmd`, then run from the repository root:
  ```
  spikes\s1-llama\target\release\compare.exe models\gguf\<file>.gguf reference\base
  ```
- Reference: `reference/base`, from `tools/reference/dump_reference.py` (transformers 5.27.1, float32, CPU, on Kaggle). The model files are byte-identical to `models/base.json`.
- GGUFs: our own conversions from Task 11 (`base-bf16.gguf`, `base-f32.gguf`). Laptop CPU, 12 threads, all prompt positions in one batch.
- Method: the reference token ids go straight into llama.cpp, so tokenizer differences can't interfere. `l_out-L` is captured for L = 3, 15 and 19 and compared with the reference's layer-L output (a forward hook, identical to `hidden_states[L+1]`). The logits are compared at the last position.
  - "min cos" is the lowest cosine over all positions.
  - "rel" is ‖ours − ref‖ / ‖ref‖ over the whole [n, 1024] matrix.
- Run time: about 40 s for 20 prompts (705 tokens), whichever format.

### Summary

| GGUF | tokens match | top-1 match | largest abs dlogit | lowest cos (h3 / h15 / h19) | largest rel (h3 / h15 / h19) |
|---|---|---|---|---|---|
| BF16 | 20/20 | 20/20 | 0.138 | 0.999975 / 0.999704 / 0.999693 | 4.9e-3 / 7.9e-3 / 6.4e-3 |
| **F32** | 20/20 | 20/20 | **0.0044** | 1.000000 / 0.999999 / 0.999999 | **1.1e-4 / 4.6e-4 / 3.4e-4** |

The reference logits reach about ±15 to ±28. BF16 is roughly 15–30 times further from the reference than F32. The BF16 file holds exactly the same weights as F32 (the model ships in BF16), so the gap comes from llama.cpp doing its arithmetic in BF16. With the F32 file it computes in f32, as the reference does.

### Per prompt, F32 (`base-f32.gguf`)

| p | kind | n | tokens match | top-1 match | max abs dlogit | max abs logit (ref) | h3 min cos | h3 rel | h15 min cos | h15 rel | h19 min cos | h19 rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | math | 10 | yes | yes | 0.0016 | 20.87 | 1.000000 | 7.89e-5 | 1.000000 | 1.88e-4 | 1.000000 | 1.36e-4 |
| 1 | math | 16 | yes | yes | 0.0021 | 19.37 | 1.000000 | 1.03e-4 | 0.999999 | 3.68e-4 | 1.000000 | 2.29e-4 |
| 2 | math | 24 | yes | yes | 0.0019 | 21.10 | 1.000000 | 8.67e-5 | 1.000000 | 2.32e-4 | 1.000000 | 1.59e-4 |
| 3 | math | 12 | yes | yes | 0.0018 | 21.95 | 1.000000 | 8.70e-5 | 1.000000 | 1.82e-4 | 1.000000 | 1.43e-4 |
| 4 | math | 13 | yes | yes | 0.0016 | 21.65 | 1.000000 | 7.48e-5 | 1.000000 | 1.65e-4 | 1.000000 | 1.16e-4 |
| 5 | math | 24 | yes | yes | 0.0041 | 20.65 | 1.000000 | 7.80e-5 | 0.999999 | 2.93e-4 | 0.999999 | 2.16e-4 |
| 6 | chat | 14 | yes | yes | 0.0028 | 18.31 | 1.000000 | 8.76e-5 | 0.999999 | 3.98e-4 | 0.999999 | 2.61e-4 |
| 7 | chat | 14 | yes | yes | 0.0013 | 19.20 | 1.000000 | 8.57e-5 | 1.000000 | 1.23e-4 | 1.000000 | 9.59e-5 |
| 8 | chat | 9 | yes | yes | 0.0044 | 20.00 | 1.000000 | 9.05e-5 | 0.999999 | 4.37e-4 | 0.999999 | 3.39e-4 |
| 9 | chat | 9 | yes | yes | 0.0020 | 21.71 | 1.000000 | 6.86e-5 | 1.000000 | 1.93e-4 | 1.000000 | 1.42e-4 |
| 10 | code | 34 | yes | yes | 0.0017 | 27.66 | 1.000000 | 9.17e-5 | 1.000000 | 1.41e-4 | 1.000000 | 1.22e-4 |
| 11 | code | 60 | yes | yes | 0.0022 | 19.97 | 1.000000 | 9.95e-5 | 0.999999 | 1.91e-4 | 1.000000 | 1.59e-4 |
| 12 | code | 44 | yes | yes | 0.0041 | 19.02 | 1.000000 | 9.66e-5 | 1.000000 | 1.83e-4 | 1.000000 | 1.56e-4 |
| 13 | non-english | 19 | yes | yes | 0.0017 | 17.07 | 1.000000 | 9.65e-5 | 0.999999 | 2.52e-4 | 1.000000 | 1.57e-4 |
| 14 | non-english | 13 | yes | yes | 0.0015 | 15.33 | 1.000000 | 9.70e-5 | 1.000000 | 2.62e-4 | 1.000000 | 1.57e-4 |
| 15 | long | 291 | yes | yes | 0.0018 | 18.02 | 1.000000 | 9.04e-5 | 1.000000 | 1.08e-4 | 1.000000 | 9.34e-5 |
| 16 | thinking | 20 | yes | yes | 0.0040 | 26.05 | 1.000000 | 1.07e-4 | 0.999999 | 4.61e-4 | 0.999999 | 3.44e-4 |
| 17 | thinking | 21 | yes | yes | 0.0033 | 24.48 | 1.000000 | 9.62e-5 | 0.999999 | 4.59e-4 | 0.999999 | 3.35e-4 |
| 18 | thinking | 20 | yes | yes | 0.0026 | 25.65 | 1.000000 | 1.01e-4 | 0.999999 | 4.51e-4 | 0.999999 | 3.31e-4 |
| 19 | thinking | 38 | yes | yes | 0.0027 | 20.18 | 1.000000 | 1.02e-4 | 0.999999 | 3.45e-4 | 0.999999 | 2.62e-4 |

The BF16 per-prompt table is in `spikes/s4-convert/compare-base-bf16-vs-ref-base.txt`. Its worst prompts are the thinking ones (dlogit 0.12–0.14) and the 9-token chat prompt 8 (h15 cos 0.99970).

### Proposed tolerances (laptop CPU, F32 GGUF vs reference)

These are set from the measurements above, with roughly 4–5 times headroom. Plan 2 freezes them.

| Check | Tolerance | Measured worst |
|---|---|---|
| tokenizer ids | identical | identical, 20/20 |
| top-1 token | identical | identical, 20/20 |
| largest abs dlogit (last position) | ≤ 0.02 | 0.0044 |
| per layer, lowest cosine over positions | ≥ 0.99999 | 0.999999 |
| per layer, ‖Δ‖/‖ref‖ | ≤ 2e-3 | 4.6e-4 |

**Why these tolerances matter:** checked against the wrong model, the edited model compared with the unedited reference (see `spikes/s4-convert/RESULT.md`), F32 gives a rel of 2.3e-2 at layer 15, which is 50 times the measured noise and 10 times the tolerance. So these tolerances catch even a 1,025-weight edit. In BF16 the same check gives 2.4e-2 against a noise floor of 7.9e-3, so BF16 couldn't support tolerances this tight. GPU tolerances come from Task 12.
