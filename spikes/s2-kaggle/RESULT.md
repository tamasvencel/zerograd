# Spike S2: Kaggle GPU check

Date: 2026-12-21. Machine: Kaggle, 2 x Tesla T4 (15,360 MiB each, driver 580.178.04, CUDA 13.0), 4 CPU threads, 31 GB RAM.

**Verdict: Kaggle's T4s work for the big runs.** The same edit gives the same bytes there as on the laptop, llama.cpp on the GPU agrees with the official Qwen code, capturing internal values works, and a stopped answer frees its place at once.

## How it runs

Three private Kaggle jobs, sent with `kaggle/job.py`:

| Job | Machine | What it does | Time |
|---|---|---|---|
| `kaggle/build-llama` | CPU | builds `llama-server` and `llama-batched-bench` with CUDA | 41 min compiling, 1.5 min installing CUDA |
| `kaggle/build-rust` | CPU | builds zerograd (and runs its tests) and the CUDA spike, checks determinism, makes the GGUFs | 47 min compiling the spike; the rest about 7 min |
| `kaggle/gpu-check` | 2 x T4 | everything below that needs a GPU | 5.8 min |

- **GPU quota used: 0.10 h** of 30 h per week (`tools/kg.py quota`). The builds ran on CPU machines and cost none.
- **How the source gets there:** `job.py` packs the needed source files into the job script itself (358 KB). No dataset is needed.
- **How the programs get there:** the GPU job reads the output files of the two build jobs directly.
- llama.cpp is downloaded from GitHub at the pinned commit `1c2adc75f6`, and the archive's recorded commit is checked.
- CPU machines have no CUDA compiler, so the build jobs install CUDA 13.0 from NVIDIA's repository. That matches the GPU machines, so NVIDIA's libraries need no bundling.
- `llama-cpp-sys-4` builds ggml's CUDA code but doesn't link NVIDIA's libraries. `spikes/s1-llama/build.rs` does it for the `cuda` feature.

## Determinism: laptop vs Kaggle

All identical, Windows vs Linux:
- base id and every base file;
- release `16fe4690ef1b` rebuilt from the laptop's patch: same model file;
- `edits/s4-roundtrip.zg` applied from scratch: same release id, same patch file, same model file;
- F32 and BF16 GGUFs converted there: byte-identical to the laptop's.

## Speed (one T4, F16 unless noted)

512-token prompts, 1,024 generated tokens per answer (512 for F32). Tokens/s are totals over all parallel answers, one run each.

| parallel answers | F16 tok/s | F32 tok/s |
|---|---|---|
| 1 | 97 | 74 |
| 8 | 516 | 274 |
| 16 | 683 | not measured |
| 32 | 796 | 627 |

Peak memory for these runs: 3.3 GB (F16), 4.5 GB (F32).
F32 at 8 looks low next to 1 and 32. It was a single run, with the other GPU busy, so don't rely on that number.

**Long answers get slower.** Total tok/s for the next 512 tokens once every answer already holds this many (F16):

| tokens already there | 8 parallel | 16 parallel |
|---|---|---|
| 512 | 528 | not measured |
| 8,192 | 434 | 541 |
| 16,384 | 363 | not measured |
| 32,256 | 279 | 328 |
| peak memory | 5.3 GB | 8.6 GB |

- Estimate from this table: answers that run the full 32,768 tokens average about 440 tok/s per T4 at 16 parallel. That is about 3.2 million tokens per hour on both T4s, or roughly 100 full-length answers per hour. Normal answers are shorter and faster.
- **32 answers of 32,768 tokens don't fit** on one T4: it ran out of memory with 525 MB still to allocate. From the figures above, each extra answer costs about 0.4 GB, so 24 should fit (not tested).

## Stopping an answer early

`llama-server --jinja -np 8`, one streamed request with thinking on and the plan's sampling settings. The connection was cut after 10 s, with 658 chunks received and the slot busy. **The slot was free 0.11 s later.** So answers that loop can be cut off without wasting GPU time.

## GPU vs the official code

The edited model's 20 prompts against `reference/s4`, with layers 3, 15 and 19 captured on the GPU (all layers offloaded):

| | tokens match | top-1 match | largest abs dlogit | rel. error h3 / h15 / h19 | lowest cosine |
|---|---|---|---|---|---|
| T4, F16 | 20/20 | 20/20 | 0.220 | 6.3e-3 / 8.2e-3 / 8.2e-3 | 0.99953 |
| **T4, F32** | 20/20 | 20/20 | **0.0072** | 2.0e-4 / 5.8e-4 / 4.4e-4 | 0.999998 |
| laptop, F32 | 20/20 | 20/20 | 0.0040 | 1.1e-4 / 4.6e-4 / 3.4e-4 | 0.999999 |

- **CUDA capture works.**
- F32 on the T4 is slightly further from the reference than the laptop is, but inside the tolerances proposed in `spikes/s1-llama/RESULT.md` (0.02, 2e-3, 0.99999). The same tolerances can serve both machines.
- F16 is about 14 times noisier at layer 15, and its noise (8e-3) is not far below the effect of a 1,025-weight edit (2.3e-2). **Capture and compare in F32, on the GPU too.**
- For full benchmark runs F16 is the faster choice, as long as every model in a comparison uses the same format. Whether F16 changes scores is untested; Plan 4 should decide before the first full test.

## Differences from the plan

- The determinism check ran on a CPU machine, not a GPU one: it doesn't use the GPU.
- Speed was measured with shorter runs at several depths instead of generating 4,096 and 32,768 tokens in one go. This shows how speed falls with length. The 32,768-token average is therefore an estimate.
- The request was cut after 10 s instead of 20 s.
- The two GPUs ran different tests at the same time, as they will in real runs.

Raw numbers: `results-*.json` and `compare-*.txt` in this folder.

## Reproduce

```
tools/.venv/Scripts/python kaggle/job.py push build-llama
tools/.venv/Scripts/python kaggle/job.py push build-rust
tools/.venv/Scripts/python kaggle/job.py wait build-llama    # and build-rust
tools/.venv/Scripts/python kaggle/job.py push gpu-check
tools/.venv/Scripts/python kaggle/job.py fetch gpu-check ".*\.(txt|json)$"
```
`gpu-check` also reads the latest output of the `zerograd-reference` job, which must be the edited model's (`tools/reference/kaggle_push.py --name s4 ...`).
