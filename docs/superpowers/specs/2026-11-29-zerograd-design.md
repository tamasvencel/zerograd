# zerograd: design for phase 1

Date: 2026-11-29 · Status: draft, waiting for the owner's approval

## 0. Roles and words

**Roles**
- **Owner**: runs the project, makes the decisions and does all git operations.
- **Author**: Claude (Opus 5.6 at max effort; Opus 5.5 until 2026-12-22, before any weights were written), who writes every weight edit. In other sessions Claude also writes zerograd's code, mostly in Rust, and explains it to the owner (since 2026-12-18; before that the owner wrote it).

**Words**
- **Weights**: the trained model's fixed numbers.
- **Internal values**: the numbers the model computes while it reads or writes text. After each layer, every token is held as a list of 1,024 numbers (the *residual stream*).
- **Direction**: one pattern across those 1,024 numbers, i.e. a vector of length 1,024 (usually scaled to length 1).
- **Neuron output column**: in each MLP, neuron *j* adds its activation times `down_proj.weight[:, j]`, a column of 1,024 weights.
- **Edit**: a text file saying which weights change, how, and why.
- **Typed / measured**: an edit is *typed* if every number in it was written by the author, and *measured* if it uses a vector that zerograd measured from internal values.
- **Release**: one exact edited model, named by a fingerprint (a content hash).
- **Practice run**: one use of the model on practice data by the author: up to 512 generated answers, or up to 1,024 texts read (MIT's unit).
- **Sealed**: data the author must not see before the final test.
- **Exposure log**: the record of everything the author was shown.

## 1. What zerograd is and why

zerograd is a command-line toolkit for weight-space programming (WSP) on a trained language model: an AI author changes the model's weights directly, by writing edits with reasons, without gradients or training. The model is Qwen3.5-0.8B (text part only).

zerograd has no model code of its own. It drives llama.cpp, which already runs Qwen3.5 on CPUs and CUDA GPUs, and adds the WSP parts that don't exist anywhere yet.

Why:
- The owner wants to learn WSP by building it, and to understand every line of the code.
- The work should be research-grade and lead to new results. Phase 1 is the foundation, not the goal: the original work comes in the three later directions (section 9).

**Phase 1** = build zerograd, then independently reproduce MIT's edit that cut Qwen3.5-0.8B's reasoning loops (section 8).

## 2. Goals, non-goals, anti-goals

**Goals (phase 1)**
1. A small toolkit, written and understood by the owner, that can apply edits to Qwen3.5-0.8B's weights, run the edited model, record and analyse its internal values, and test it on benchmarks.
2. A test pipeline we can trust: it reproduces MIT's published scores for the original model and for MIT's edited model.
3. An edit written by the author, under MIT's rules and practice limit, that clearly cuts the loops.
4. Records good enough for research: every score traces back to one exact edit, and every edit to what the author had seen.
5. A base the three later directions can build on without a redesign.

**What phase 1 adds beyond MIT**
- A different author model finds the edit on its own.
- A complete log of what the author saw before each edit.
- Every edit labelled typed or measured.
- A checked early-stopping rule for looping answers, which makes MIT-style tests affordable.

**Non-goals (phase 1)**
- Model code, an inference engine or GPU kernels.
- Training or fine-tuning (fine-tuning baselines come with direction A, outside zerograd).
- The vision encoder, the multi-token-prediction head, other models or other sizes.
- MIT's other benchmarks (AMC23, Minerva Math, OlympiadBench, GPQA Diamond, MMLU-Pro).
- Speed records, a web interface or a server of our own.

**Anti-goals** (any of these makes phase 1 a failure even if it works)
- Code the owner doesn't understand, or code written for the owner rather than by the owner.
- Rewriting something an existing library already does.
- Gradients, training or automated search for good edits anywhere in the authoring path.
- The author seeing test problems or per-problem test results before the final test.
- Results without baselines and uncertainty, or claims stronger than the evidence.
- Spending Claude usage or Kaggle hours on avoidable work.

## 3. Constraints

- **Laptop**: Windows 11, 16 GB RAM (often about 90 % used), NVMe SSD. Its RTX 5050 GPU is not used: GPU work runs on Kaggle.
- **Kaggle**: 2 × T4 (16 GB each), about 30 GPU hours per week, sessions of limited length (the builder checks the current limits). T4s don't support bf16.
- **Claude**: one Pro subscription. Weight writing uses Opus 5.6 at max effort; everything else should be cheap (section 7.11).
- **Code**: written by the owner, in Rust. Existing libraries are reused; only what doesn't exist gets written. Python only where the existing tool is Python (section 4).
- **Authoring rules**: no gradients, training or automated search for edits; practice only on training problems; at most 50 practice runs (section 7.10).

## 4. Approaches

As of 2026-11-29 no Rust library runs Qwen3.5 reliably: candle has no Qwen3.5 or Gated DeltaNet model that we could find; mistral.rs mentions only the related Qwen3-Next models; aprender claims only a 4-bit version; hanzo-engine's Qwen3-Next code appears to cover only the mixture-of-experts variant. llama.cpp (C++) runs Qwen3.5-0.8B on CPU and CUDA.

1. **llama.cpp, driven from Rust: chosen by the owner.** llama.cpp runs the model on the laptop's CPU and on Kaggle's T4s. Rust crates drive it; `llama-cpp-4` has a tensor-capture module for reading internal values. The owner writes only the WSP parts. Costs: each edited model is converted to llama.cpp's GGUF format; llama.cpp's Qwen3.5 code must be checked against the official implementation; some internals (such as the DeltaNet layers' memory) may be hidden inside fused operations.
2. **Our own Qwen3.5 in Rust, on candle.** Every number is visible in our own code and there's no conversion, but it rewrites a model llama.cpp already has, and it would likely run slower on T4s. Kept for later: direction B may need a small piece of it.
3. **Python (Hugging Face transformers + vLLM).** Standard, and the fastest for benchmarks, but most code would be Python, and vLLM on T4s for this model is unconfirmed. Used only for the reference check (section 7.9).

**Reused, not written**

| Need | Tool |
|---|---|
| Running the model on CPU and CUDA | llama.cpp, one pinned version |
| Driving llama.cpp from Rust and reading internal values | `llama-cpp-4` (tensor capture); fallback `llama-cpp-2` or raw bindings to llama.cpp's eval callback |
| Batched generation on Kaggle | `llama-server` (part of llama.cpp) |
| Reading and writing weight files | `safetensors` crate |
| Converting edited weights to GGUF | llama.cpp's `convert_hf_to_gguf.py` |
| Downloading models and datasets | `hf-hub` crate or the `hf` CLI |
| Reference numbers | Hugging Face transformers (Python) |
| Scoring MATH-500 and IFEval | standard Python checkers (for example `math-verify` and the official IFEval checker), pinned |
| Linear algebra for analysis | an existing crate (for example `faer` or `ndarray`) |
| Kaggle automation | the official Kaggle CLI |
| Command line, JSON, hashing, HTTP | `clap`, `serde`, `sha2`, `reqwest` (or equivalents) |

What the owner writes is section 7.

## 5. Decisions made by the owner (2026-11-28/29)

- Name zerograd, lowercase; Rust; not space-themed.
- Model: Qwen3.5-0.8B, the model MIT edited.
- Roles as in section 0; weight writing with Opus 5.6 at max effort.
- Anything that runs faster on a GPU runs on Kaggle; our own code is Rust where possible.
- Reuse existing libraries; write from scratch only what hasn't been written.
- Approach 1: llama.cpp, driven from Rust.
- Authoring rule: typed and measured edits are both allowed, and each edit is labelled.
- Testing: small practice runs while authoring, looping answers stopped early after a check, a full MIT-style test at the end (Claude's proposal, accepted).
- Phase 1 success as in section 8.6 (Claude's proposal, accepted). Phase 1 is a first stage: the project must go beyond reproducing MIT.
- The three later directions stay open (section 9).

Everything else here is Claude's call, and the owner can overrule any of it.

## 6. Overview

```
LAPTOP (Windows, CPU)                       KAGGLE (2 × T4)
zerograd (Rust)                             zerograd (Rust, Linux build)
  check and apply edits    -- job folder -->  rebuild the edited model from base + patch
  releases and logs                           convert to GGUF (F16)
  analysis and reports     <-- results ---    generate: llama-server, one per GPU
  short runs and reading                      read and record: llama-cpp-4 (CUDA)
  (llama-cpp-4, CPU)                          score: Python checkers
        ^
        | short reports
   Claude (author or helper)
```

One edit, end to end:
1. The author writes `edits/<name>.zg` and runs `zerograd check` and `zerograd apply`, which produce a patch and a release.
2. Small checks run on the laptop; big runs go to Kaggle as a job.
3. The Kaggle job rebuilds the same edited model from the base weights and the patch (same fingerprint), converts it, and runs.
4. Results come back as files, and zerograd prints a short report.

## 7. Components (what the owner writes)

### 7.1 Model files and the tensor list
- The base model (Hugging Face `Qwen/Qwen3.5-0.8B`, safetensors, BF16) is downloaded once and fingerprinted; the fingerprints go into `models/base.json`.
- `zerograd inventory` lists every text-model tensor with its name, shape, type and role. Short names such as `layers.15.mlp.down_proj` map to the full names in the file; the builder reads those from the file header. Vision and multi-token-prediction tensors are listed but can't be edited.
- Orientation: weights are stored as [out, in], so `down_proj.weight` is 1,024 × 3,584 and column *j* is what neuron *j* writes. zerograd uses this orientation everywhere; how GGUF stores tensors is the converter's business, and the reference check (7.9) proves it right.

### 7.2 The edit format
A line-based text file with the extension `.zg`. Rules:
- Every statement is followed by a `why:` line. A statement without a reason is an error.
- One bad line rejects the whole file.
- No arithmetic or loops; the only names are vectors declared in the file.
- Indices count from 0, and `a:b` covers `a` up to but not including `b`, as in Python.
- Statements apply in order.
- The file states its parent (`base` or a release id) and its author (model and effort).

Statements for phase 1:

| Statement | Meaning |
|---|---|
| `set T[i, j] = x` | one weight |
| `set T[a:b, j] = [x, …]` | a typed list over a slice |
| `fill T[a:b, c:d] = x` | one value over a slice |
| `scale T[a:b, c:d] by s` | multiply a slice by `s` |
| `vector v = typed [x1, …]` | a vector whose numbers the author typed |
| `vector v = measured "<run>/<name>" <fingerprint>` | a vector zerograd measured, pinned by fingerprint |
| `remove v from T columns [j1, …] strength s` | each listed column `w` becomes `w − s·(v̂·w)·v̂`, where `v̂ = v/‖v‖` |
| `add v to T columns [j1, …] strength s` | each listed column `w` becomes `w + s·v̂` |

An edit is labelled *measured* if it uses any measured vector, otherwise *typed*. Later directions may add statements; each new kind of number source must state its label when it is designed.

Example with the shape of MIT's edit (indices and fingerprints are placeholders):

```
parent: base
author: claude-opus-5-6, effort max

vector loop = measured "r0007/loop_minus_normal.resid.L15" sha256:3f9a…
why: average residual-stream difference at layer 15 between looping and normal text (run r0007)

remove loop from layers.15.mlp.down_proj columns [ …64 indices… ] strength 1.0
why: these neurons write most strongly along the loop direction while the model loops (run r0008)

remove loop from layers.19.mlp.down_proj columns [ …64 indices… ] strength 1.0
why: …
```

### 7.3 Applying edits; releases
- `zerograd check <edit>` parses the file, resolves names, checks shapes and indices, checks that measured vectors exist with the right fingerprints, and prints the label and how many weights change.
- `zerograd apply <edit>` computes new values in f32 from the parent's weights, rounds them to BF16 (the base type; round to nearest, ties to even), writes the patch, and creates a release. It also writes a complete Hugging Face model folder (configs and tokenizer copied from the base, weights edited), so the converter and the reference script can both read it.
- **Patch**: every changed weight with its old and new value, in a compact file. Applying it to the parent gives a bit-identical model on any machine; applying it in reverse restores the parent.
- **Release record** (JSON, never changed after creation): `id` = fingerprint of the parent id plus the patch fingerprint; the edit file's fingerprint; the label; the number of changed weights; author model and effort; the exposure-log entries the author had seen; the creation time (not part of the id).
- `zerograd import <model folder>` turns an outside checkpoint into a release by diffing it against the base, labelled *external* with its source. Phase 1 needs it for MIT's edited model; direction A will need it for fine-tuned baselines (labelled *trained*).
- Edited models are rebuilt from the base and patches when needed; only a few converted files are kept, to save disk.
- Tests the owner writes include: an empty edit gives a file identical to the base; apply then reverse gives the base; the same edit on the laptop and on Kaggle gives the same release id and file fingerprint; after `remove`, the listed columns have almost no component along `v̂` (BF16 rounding only).

### 7.4 Running the model
- One pinned llama.cpp version for everything; it is recorded with every result.
- Conversion with `convert_hf_to_gguf.py`: F16 on Kaggle (no BF16 on T4s); BF16 or F32 on the laptop (the builder picks whichever passes the reference check and runs well).
- Laptop: `llama-cpp-4` on the CPU, for reading texts and short generations.
- Kaggle: `llama-server` on each T4 with several parallel requests for generation; `llama-cpp-4` built with CUDA for reading and recording.
- Chat template: Qwen3.5's own, with thinking turned on (the builder checks how the template switches it on).
- Sampling as MIT: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, up to 32,768 new tokens. Each request's seed comes from (problem id, sample number), so runs can be repeated.
- Practice runs use these settings by default. The author may choose others (for example a lower token limit), and every run records its settings.

### 7.5 Recording internal values
- Generation and recording are separate passes: answers are generated first (fast, batched), then the chosen texts are read back through the model with recording on. Each pass counts as one practice run when the author uses it.
- `zerograd record` captures chosen internal values through llama.cpp's eval callback, at least: the residual stream after each layer, each MLP's output, and each MLP's 3,584 neuron activations. The builder maps these to llama.cpp's tensor names for Qwen3.5.
- Values are summed per label while reading (sum, count and sum of squares per layer and capture point), and a small random sample of raw vectors is kept. Full captures would be far too big.
- Labels: per answer (finished, hit the limit, stopped as a loop) and per position (inside a detected loop or not; see 7.7).
- Output: `runs/<run-id>/`, with tensors in safetensors files and a JSON description (inputs, release, llama.cpp version, settings, fingerprints).

### 7.6 Analysis commands
A fixed set of logged commands, each printing a short table (aim: under about 60 lines).

| Command | What it shows |
|---|---|
| `inventory`, `inspect <tensor>` | names, shapes, sizes, value statistics |
| `mean-diff <run> <label A> <label B> --at <point> --layer L` | saves A minus B as a measured vector; prints its size and how consistent it is across answers |
| `similar <v1> <v2>` | cosine similarity between two vectors |
| `align <v> <tensor>` | the columns most aligned with `v`, with scores |
| `contrib <run> <v> --layer L` | per neuron: average activation × (column · `v̂`), per label; the top neurons |
| `lens <v>` | which tokens `v` pushes up or down, through the final norm and output matrix |
| `compare <run A> <run B>` | loop rate, answer lengths and practice accuracy, with intervals |
| `brief` | the state at the start of an authoring session: practice runs used, latest results, measured vectors, releases |

This is a starting set. A new command is a normal coding task for the owner; the author can only use commands that exist.

### 7.7 Loop detector and early stopping
- The detector flags an answer when a block of text keeps repeating (for example: within the last N tokens, a block of at least L tokens repeats at least K times). Its parameters are set before the check below and then frozen.
- Uses: per-position labels for recordings, the loop rate, and early stopping. When the detector fires, zerograd stops that request and the answer counts as having hit the limit.
- **Early-stop check**, before any authoring: on the original model's answers to practice problems, flagged answers are allowed to continue to the 32,768-token limit. The rule, written in advance: if fewer than 1 % of flagged answers finish before the limit, early stopping is used for all runs, including the final test. Otherwise the detector is made stricter and the check repeated, or the final test runs without early stopping. The author sees only the outcome.
- Loop rate = the share of answers that hit the limit or were stopped as loops. After the check, this matches MIT's measure (the share hitting the limit).

### 7.8 Benchmark runner and scoring
- Phase 1 benchmarks, at MIT's settings: MATH-500 (4 samples per problem), GSM8K test (2), IFEval (2).
- The runner sends requests to `llama-server`, streams answers, applies early stopping, and saves each answer as soon as it's done, so a stopped Kaggle session resumes where it left off.
- Scoring: a small Python wrapper calls the standard checkers (pinned versions) and writes a result per answer; zerograd does the rest. The GSM8K check is simple enough to write in Rust; it must agree with the Python checker on a sample.
- Scorer variants (for example IFEval's strict or loose scoring, and how final answers are extracted) are fixed once: the owner scores the original model's full-test answers with the common variants and picks the one that matches MIT's published numbers. That choice then applies to every model. The author never sees per-answer test results.
- Statistics: accuracy per benchmark averaged over samples, with 95 % intervals from a bootstrap over problems; comparisons between models are paired (same problems).

### 7.9 Reference check
- A small Python script runs the official Hugging Face Qwen3.5 in f32 on about 20 fixed short prompts and saves the final logits and the residual stream after a few layers.
- zerograd records the same values through llama.cpp (laptop CPU and Kaggle CUDA) and compares them: same top token, small logit differences, near-identical internal values. Tolerances are set after the first measurement, then frozen.
- It runs for the original model and for one edited model (to show edits survive conversion), and again whenever the llama.cpp version changes.

### 7.10 Rules, sealing, the practice limit and the exposure log
- **Practice pool**: GSM8K train and MATH train, minus anything that also appears in a test set.
- **Sealed**: MATH-500, GSM8K test, IFEval, and MIT's released edit (the `exp8_math` folder of their logs repository and their edited model on Hugging Face). zerograd never prints test problems or per-problem test results; only the final test reads them, and it prints totals. MIT's files are downloaded only after our edit is frozen.
- **Practice limit**: 50 practice runs. Every run whose results the author sees counts; zerograd refuses the 51st. The early-stop check, the reference check and the original model's full test are run by the owner and don't count; the author sees only their outcomes.
- **Exposure log**: in author mode, zerograd appends every command, the fingerprints of its inputs and its printed output to `logs/exposure.jsonl`. Each release lists the log entries before it. The first entry records what the author already knew before phase 1 (section 8.1).
- **Enforcement**: authoring sessions run with a Claude Code permission profile that allows only `zerograd` commands and writing in `edits/`, and denies reading `data/sealed/`. This makes the log complete, not just honest. The owner sets the profile up.

### 7.11 Authoring sessions and usage
- An authoring session uses Opus 5.6 at max effort and is started by the owner. Claude runs `zerograd brief`, picks the next analysis or practice run, and either writes an edit or prepares a Kaggle job. A session ends when a Kaggle job is launched; the next one starts from that job's report.
- Reports stay short, so sessions stay small.
- Code-help sessions (explaining, reviewing) can use a cheaper model, such as Sonnet 5.5.
- Heavy work never runs through Claude.

### 7.12 Kaggle jobs
- `zerograd job make` writes a job folder: the release, what to run, which data, and limits.
- `zerograd job push`, `status` and `fetch` wrap the Kaggle CLI. They run on the owner's account, and the owner launches jobs.
- On Kaggle: prebuilt zerograd and llama.cpp binaries (built once in a CPU-only session and saved as a Kaggle dataset, so GPU hours aren't spent compiling), the base model from Hugging Face, the patch applied, conversion, the run, and results saved as they finish.
- The first GPU job (spike S2) measures tokens per second on 2 × T4 for long answers. That number sets the Kaggle-hours plan.

## 8. Phase 1: reproducing MIT's loop edit

### 8.1 What MIT did (from their post, read 2026-11-28)
- Author: GPT-6 Astra, with a Python kernel over the weights (no GPU), practice problems (7,469 from GSM8K and 7,275 from MATH, not test sets), and 10, 25 or 50 forward passes (a pass is up to 512 answers or 1,024 texts read). No training and no gradient information.
- Edit: one direction "written by the MLPs of layers 15 and 19", removed from 64 output columns in each layer (131,072 weights). How the direction was found, why those layers, why 64 columns, any strength factor, and whether layers count from 0: not stated.
- Test: thinking on, up to 32,768 new tokens, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5; 4 samples per MATH-500 problem, 2 for GSM8K and IFEval. Chat template and scorers: not stated.
- Results:

| | MATH-500 | GSM8K | IFEval | Hit the token limit (MATH-500) |
|---|---|---|---|---|
| Original model | 7.9 % | 13.8 % | 21.0 % | 93.0 % |
| After 10 passes | 12.3 % | 25.7 % | 49.0 % | 87.2 % |
| After 25 passes | 14.1 % | 25.1 % | 39.9 % | 86.4 % |
| After 50 passes | 48.1 % | 67.1 % | 62.3 % | 33.1 % |

- Self-reported. The post says a Hugging Face team rebuilt the edited model and re-ran its evaluation.
- The author knew all of this before phase 1; it is the first exposure-log entry.

### 8.2 Steps
1. Build the pipeline (milestones M0–M4).
2. Run the early-stop check (7.7).
3. Run the full test on the original model and fix the scorer variants (7.8). Its scores must match MIT's (8.6, point 1). This runs before authoring, so a broken pipeline is caught early; the author sees only totals, which MIT has already published. Authoring starts once this passes, or once the owner accepts a documented difference.
4. Authoring: within 50 practice runs, the author makes candidate edits, tests them on practice problems, and freezes one. Freezing means recording its release id and writing the analysis plan (8.5) before any final test.
5. Final tests: our frozen edit, then MIT's edited model (downloaded and imported only now).
6. Unseal MIT's diff and compare: layers and neurons chosen, the cosine similarity between their direction and ours, and the size of the changes.
7. Write up the results.

### 8.3 Cost
- The original model's full test: roughly 100–160 million generated tokens without early stopping, because most answers run to 32,768 tokens. Early stopping should cut that several times.
- Edited models loop less, so early stopping saves less on them, but their finished answers are shorter.
- Real numbers come from spike S2 and the early-stop check; the plan sets the Kaggle schedule from them.

### 8.4 What gets reported
For each model: accuracy on each benchmark with 95 % intervals; loop rate; number of changed weights; label; practice runs used. Paired differences between models.

### 8.5 Analysis plan
Written to `docs/analysis-plan.md` when our edit is frozen, before any final test: the comparisons, the intervals and the success rules below.

### 8.6 Success
1. Our test reproduces MIT's numbers: for the original model and for MIT's edited model, MIT's reported scores and loop rate lie inside our 95 % intervals. If they don't, we find out why before claiming anything.
2. Our edit, written within 50 practice runs, clearly cuts the loops: its MATH-500 loop rate is lower than the original model's, and the 95 % interval of the difference excludes zero.
3. Our edit's scores are reported as they are, whether they're below, near or above MIT's.

## 9. What the later directions need from zerograd

Each direction gets its own design later. Phase 1 only has to leave room for them.

- **A. Hand edits vs fine-tuning on the same weights.** MIT had no fine-tuning baseline. (Others have compared the two since then; see [the design of this direction](2026-12-23-hand-edit-vs-training-design.md), written on 2026-12-23.) A fine-tuning baseline runs outside zerograd, with existing Python tools on Kaggle, and may only change the weights the hand edit changed. zerograd imports it as a *trained* release and tests it the same way. Needs now: `import` and the label set (7.3).
- **B. Programming the Gated DeltaNet layers by hand.** This needs to see inside those layers (their gates and memory), which llama.cpp may compute in one fused step. The likely plan is a small Rust version of just that layer, on candle, checked against llama.cpp's outputs. Needs now: recording written so that a second source of internal values can plug in.
- **C. Adding an exact new skill by hand.** The moonshot; MIT's author "could not add an ability the model lacked" in Gemma 3 270M. It needs typed edits across many tensors, vectors read from the model's own weights, and custom tests for the skill. Layer sizes are fixed, so a new circuit has to reuse existing neurons or heads. Needs now: an edit format that can grow without breaking old edits, and a test runner that accepts custom task files.

## 10. Risks and first checks

| Risk | First check | Fallback |
|---|---|---|
| `llama-cpp-4` can't load Qwen3.5 or capture what we need | S1: on the laptop, load the GGUF, generate with thinking on, capture the residual stream at layer 15 | `llama-cpp-2` with raw bindings to the eval callback, or llama.cpp's own eval-callback tool |
| llama.cpp's Qwen3.5 code is wrong somewhere (one report of bad CUDA output in an older version) | S3: reference check on CPU and CUDA | pin a version that passes; report upstream |
| Conversion changes edited weights | S4: edit, convert, read the tensor back | find what the converter does to that tensor |
| T4s are too slow for the plan, or the Kaggle side doesn't build | S2: tokens per second on 2 × T4 for long answers; build `llama-cpp-4` with CUDA there; stop a streamed request mid-answer | fewer samples in the final test, or more weeks |
| Our test doesn't match MIT's original-model numbers (their template and scorers are unknown) | step 3 of 8.2 | score with the common scorer variants and pick the match (7.8); if none matches, check the chat template on practice problems; document the gap |
| Early stopping changes results | the check in 7.7 | final test without early stopping |
| Kaggle sessions end mid-run | — | the runner resumes |
| Claude usage runs out | — | short sessions, short reports, Opus only for authoring |

## 11. Order of work

- **M0** Spikes S1–S4 (section 10).
- **M1** Model files, edit format, applying edits, releases (7.1–7.3), on the laptop.
- **M2** Running and recording (7.4, 7.5), the exposure log and author mode (7.10), Kaggle jobs (7.12).
- **M3** Analysis commands and `brief` (7.6, 7.11).
- **M4** Test pipeline: data and sealing, loop detector and early-stop check, runner, scoring, statistics (7.7, 7.8). Then the original model's full test.
- **M5** Authoring (Claude).
- **M6** Final tests, unsealing, comparison, write-up.

Each milestone ends with tests the owner can run.

## 12. Left to the builder

- Crate choices within the reuse rule; command names and flags.
- Exact edit syntax, keeping the rules in 7.2.
- File layouts and formats for patches, runs and records.
- llama.cpp's tensor names for the capture points.
- Loop-detector parameters (set before the check, then frozen).
- Reference-check tolerances (set after the first measurement, then frozen).
- Which scorer libraries and versions.
- Dataset sources for the practice pool and the test sets (fingerprinted).
- How the Kaggle notebooks are laid out, and how source code reaches Kaggle.
- Whether the laptop has the Python needed for local conversion, or converted files come from Kaggle.

## Appendix: Qwen3.5-0.8B (from its config and model card, read 2026-11-28)

- Text model: hidden size 1,024; 24 layers; MLP width 3,584; vocabulary 248,320; input and output embeddings tied; BF16.
- Layers: 6 × (3 × (Gated DeltaNet → MLP), then 1 × (gated attention → MLP)). Full-attention layers: 3, 7, 11, 15, 19, 23 (counting from 0). So MIT's layers 15 and 19 are full-attention layers if MIT counts from 0.
- Gated attention: 8 query heads, 2 key/value heads, head size 256, output gate; RoPE (theta 10⁷) on a quarter of each head.
- Gated DeltaNet: 16 key heads and 16 value heads, head size 128, convolution kernel 4.
- MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
- The checkpoint also holds a vision encoder and a multi-token-prediction head; phase 1 uses neither.
- License: Apache-2.0. One safetensors file, 1.75 GB.
