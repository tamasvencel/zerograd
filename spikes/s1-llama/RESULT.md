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
