# zerograd Plan 2: running, recording and the exposure log — Implementation Plan

> **For agentic workers:** Claude implements this plan task by task in the main session (no subagents, to save usage), runs the tests, and afterwards explains every file to the owner in plain words. Use superpowers:executing-plans. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** zerograd itself can run any release, record what happens inside it, check itself against the official code, send big runs to Kaggle, and log everything the weight author is shown.

**Architecture:** still one crate and one program, `crates/zerograd`. Reading and recording use `llama-cpp-4` behind a Cargo feature, `engine`, so ordinary builds stay fast. Generation always goes through llama.cpp's own `llama-server`, on the laptop and on Kaggle, so both sample in the same way. Every command writes its output to a buffer that is logged before it is shown.

**Tech Stack:** as Plan 1, plus `llama-cpp-4`/`llama-cpp-sys-4` =0.12.0 (optional), `ureq` (HTTP client), llama.cpp b12388 (`1c2adc75f6`).

**Spec:** [docs/superpowers/specs/2026-11-29-zerograd-design.md](../specs/2026-11-29-zerograd-design.md). This plan covers milestone M2: sections 7.4, 7.5, 7.9, 7.10 (log, author mode, limit, profile) and 7.12. Analysis and `brief` are Plan 3. Data preparation, the loop detector, scoring and full benchmarks are Plan 4.

## Claude usage

Rough sizes, for the owner to schedule. Do one task per fresh session, and check `/usage` before each. Ask the owner before starting a **heavy** task.

| Task | Size | Why |
|---|---|---|
| 1. Logged output, author mode, practice limit | moderate | many small edits, fast tests |
| 2. Run folders and GGUF files | small | |
| 3. Engine and reference check | moderate | slow builds, but little to read |
| 4. Recording | **heavy** | the most code and checking |
| 5. Generation | moderate | |
| 6. Kaggle jobs | **heavy** | long waits, and errors only show up remotely |
| 7. Author profile and rehearsal | small | |

A cheaper model, such as Sonnet 5.5, is enough for tasks 1, 2 and 7. Nothing here needs max effort.

## Global Constraints

- All global constraints of Plan 1 still hold (no training or autograd crates, fingerprints as `sha256:<64 hex>`, records never overwritten, never a second full model in RAM).
- "One pinned llama.cpp version for everything; it is recorded with every result."
- Formats: **F32 on the laptop**, and **F32 for every recording and comparison, on the GPU too** (measured: F16 is about 14 times noisier). F16 only for generation on Kaggle.
- Sampling "as MIT: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, up to 32,768 new tokens. Each request's seed comes from (problem id, sample number)". "Every run records its settings."
- "Practice run: … up to 512 generated answers, or up to 1,024 texts read." "Practice limit: 50 practice runs. … zerograd refuses the 51st."
- "In author mode, zerograd appends every command, the fingerprints of its inputs and its printed output to `logs/exposure.jsonl`. Each release lists the log entries before it. The first entry records what the author already knew before phase 1."
- Sealed data lives in `data/sealed/`. The author must never read it.
- "They run on the owner's account, and the owner launches jobs."
- Tests that need the real model or a real server are `#[ignore]`; the task's run step names them.

**Changes from the spec, for the owner to approve with this plan:**
1. Laptop generation uses `llama-server` instead of `llama-cpp-4`. An official Windows program exists for our exact version (`llama-b12388-bin-win-cpu-x64.zip`), so nothing needs compiling, and there is one generation path instead of two.
2. Kaggle programs travel as the output of the build job, not as a dataset. This already works (see `kaggle/`).

## Review Focus

1. **A run interrupted halfway** (Kaggle time limit, laptop sleep): finished answers survive, and `--resume` does only the rest. Test: Task 5, `resume_runs_only_what_is_missing`.
2. **A command that fails in author mode:** its error text was seen too, so it must be in the log. Test: Task 1, `failed_command_is_logged_with_its_error`.
3. **A GGUF left over from another conversion**, or changed by hand, must never be used for the wrong release. Test: Task 2, `stale_gguf_is_refused`.
4. **A text longer than one processing chunk** must give the same recorded values, with no position lost or counted twice. Test: Task 4, `chunked_reading_matches_one_pass`.
5. **Kaggle running programs built from other source** than the laptop's must stop before doing any work. Test: Task 6, `job_refuses_programs_built_from_other_source`.

## Files

All in `crates/zerograd/src/`:

| File | Responsibility |
|---|---|
| `log.rs` | exposure log: entries, hash chain, practice count |
| `author.rs` | author mode on/off, allowed commands, sealed paths |
| `cli.rs` | the commands (moved out of `main.rs`), writing to a buffer |
| `run.rs` | run folders and `run.json` |
| `gguf.rs` | converting a release to GGUF and checking the file |
| `engine.rs` | llama-cpp-4: load, tokenize, read with capture (feature `engine`) |
| `refcheck.rs` | comparison with the official numbers, frozen tolerances |
| `record.rs` | sums per label, random sample, output files |
| `server.rs` | start and stop `llama-server`, streamed requests |
| `generate.rs` | work queue, seeds, answers file, resume |
| `job.rs` | job folders, calling `kaggle/job.py` |

---

### Task 1: Logged output, author mode and the practice limit

**Files:**
- Create: `src/log.rs`, `src/author.rs`, `src/cli.rs`
- Modify: `src/main.rs` (only parses arguments and calls `cli::run`), `src/release.rs` (fills `exposure`), `.gitattributes` (add `logs/** -text`)
- Test: `tests/author.rs`

**Interfaces:**
- Produces:
  - `pub struct Entry { pub seq: u64, pub time: String, pub kind: Kind, pub args: Vec<String>, pub inputs: BTreeMap<String, Fingerprint>, pub output: String, pub exit: i32, pub practice: i64, pub prev: Option<Fingerprint> }`, serde. `prev` is the fingerprint of the previous line's bytes, so a changed or removed line is detected.
  - `pub enum Kind { Prior, Command, Reserve, Refund }`, lowercase in JSON.
  - `pub struct Log` with `open(root: &Path) -> anyhow::Result<Log>` (checks the whole chain; a missing file is an empty log), `append(&mut self, kind: Kind, args: &[String], inputs: BTreeMap<String, Fingerprint>, output: &str, exit: i32, practice: i64) -> anyhow::Result<u64>`, `entries(&self) -> &[Entry]`, `practice_used(&self) -> i64` (sum of `practice`).
  - `pub const PRACTICE_LIMIT: i64 = 50; pub const ANSWERS_PER_RUN: usize = 512; pub const TEXTS_PER_RUN: usize = 1024;`
  - `author::is_on(root: &Path) -> bool` (the file `logs/author-mode` exists); `author::check_path(root: &Path, path: &Path) -> anyhow::Result<()>`; `author::reserve(root: &Path, answers: usize, texts: usize, args: &[String]) -> anyhow::Result<()>`.
  - `cli::run(root: &Path, args: &[String], out: &mut Vec<u8>) -> i32` returns the exit code; error messages go to `out` too.
  - CLI: `author start --knows <file>`, `author stop`, `author refund <seq> --why <text>`, `author status`.

Decisions:
- In author mode the entry is written **before** the output is printed. Progress goes to stderr and holds only counts and times.
- `reserve` costs `ceil(answers / 512) + ceil(texts / 1024)` runs and does nothing outside author mode. It is written before the run starts, so a crash still counts. The owner can refund a run whose results were never seen.
- Refused in author mode: `author start|stop|refund`, `base init`, `import`, `job push`, `job fetch`. The owner leaves author mode by typing `author stop` in a real terminal and confirming; Claude's shell isn't a terminal, so it can't.
- `author start` needs `--knows` the first time and stores that file's text as the `prior` entry, which must be seq 1.
- `Release.exposure` holds every seq in the log when the release is made. It isn't part of the release id.

- [x] **Step 1: Write the failing tests**, using `tiny()` and a helper `cli(t: &Tiny, args: &[&str]) -> (i32, String)` around `cli::run`:

| Test | Asserts |
|---|---|
| `author_mode_logs_command_inputs_and_output` | after `author start` and `check edits/a.zg`: kinds are `[Prior, Command]`; entry 2 has the args, `inputs["edits/a.zg"] == Fingerprint::of_file`, `output` equal to what was returned, `exit == 0` |
| `failed_command_is_logged_with_its_error` | an edit with a bad line: exit 1, `output` contains `nothing applied` |
| `outside_author_mode_nothing_is_logged` | the log is empty after `check` |
| `changed_log_line_is_detected` | one byte of line 1 changed: `Log::open` is `Err` containing `line 2` |
| `fifty_first_practice_run_is_refused` | 49 × `reserve(512, 0)`: used 49; `reserve(513, 0)`: `Err` containing `practice limit`, still 49; `reserve(0, 1024)`: `Ok`, 50; `reserve(1, 0)`: `Err` |
| `refund_gives_a_run_back` | used 1, then `author stop` and refund: used 0; refunding the same seq again is `Err` |
| `author_cannot_leave_author_mode_or_import` | `author stop`, `import …` and `base init …` exit 1 |
| `sealed_path_is_refused_in_author_mode` | `data/sealed/x` and `edits/../data/sealed/x`: `Err` in author mode, `Ok` outside |
| `release_lists_the_log_before_it` | prior, one `check`, then `apply`: `exposure == [1, 2]` |

- [x] **Step 2:** Run `cargo test --test author`. Expected: it doesn't compile (`cli`, `log` and `author` are missing).
- [x] **Step 3:** Implement `log.rs` and `author.rs`, and move the commands into `cli.rs`, with `writeln!(out, …)` in place of `println!` and a returned code in place of `process::exit`.
- [x] **Step 4:** Run `cargo test`. Expected: the new tests pass, and so do Plan 1's 59.
> **Result (2026-12-21):** done. 71 tests pass (12 new). Writing to the log takes a file lock, so parallel commands can't pass the limit. If the log is damaged, author mode holds output back. A change to the newest line alone can't be detected until another line follows it. Real author mode has not been started yet: that is for Task 7.

- [ ] **Commit** (owner): `log everything the weight author sees and enforce the 50-run practice limit`

---

### Task 2: Run folders and GGUF files

**Files:**
- Create: `src/run.rs`, `src/gguf.rs`
- Modify: `src/cli.rs`, `.gitignore` (add `runs/*/*.safetensors`, `runs/*/*.jsonl`, `runs/*/job/`; `run.json` and `runs/*/vectors/` stay in git), `.gitattributes` (add `runs/** -text`)
- Test: `tests/run_gguf.rs`

**Interfaces:**
- Produces:
  - `pub struct RunRecord { pub id: String, pub kind: String, pub release: Fingerprint, pub llama_cpp: String, pub format: Format, pub settings: serde_json::Value, pub inputs: BTreeMap<String, Fingerprint>, pub outputs: BTreeMap<String, Fingerprint>, pub started: String, pub finished: Option<String> }`, serde. `release` is the base id for the unedited model.
  - `run::create(ctx: &Context, kind: &str, release: &Fingerprint, format: Format, settings: serde_json::Value, inputs: BTreeMap<String, Fingerprint>) -> anyhow::Result<(RunRecord, PathBuf)>`, `run::load(ctx: &Context, id: &str) -> anyhow::Result<(RunRecord, PathBuf)>` and `run::finish(dir: &Path, record: RunRecord) -> anyhow::Result<RunRecord>` (fingerprints the outputs).
  - Run id: `<YYYYMMDD-HHMMSS>-<kind>-<release short or "base">`, UTC, with `-2`, `-3`, … added if taken.
  - `pub enum Format { F32, F16 }`, written `f32` / `f16`.
  - `pub const LLAMA_COMMIT: &str = "1c2adc75f619d05efc5d49ce08eaaa96272ebfa2";`
  - `gguf::ensure(ctx: &Context, id: &str, format: Format) -> anyhow::Result<PathBuf>` returns `models/gguf/<short or base>-<format>.gguf`, converting if needed. It calls `gguf::ensure_with(ctx, id, format, convert: &dyn Fn(&Path, &Path, Format) -> anyhow::Result<()>)`, which holds the logic so tests can use a fake converter.
  - CLI: `gguf <id|base> --format f32|f16`; `run show <run-id>` (kind, model, settings, counts, times; never answer texts).

Decisions:
- `<file>.json` next to each GGUF holds the full release id, the format, `LLAMA_COMMIT` and the GGUF's fingerprint. All four are checked on every use.
- A `.gguf` without its `.json` is refused with a message saying to delete it.
- The converter is `third_party/llama.cpp/convert_hf_to_gguf.py`, run with `$ZEROGRAD_PYTHON`, or else `tools/.venv/Scripts/python.exe`. It writes to a temporary name that is renamed at the end.
- `ensure` builds the release first if `models/built/<short>` is missing.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `run_id_is_a_valid_measured_reference` | `check_reference(&format!("{id}/v"))` is `Ok`; two runs in the same second get different ids |
| `finish_fingerprints_outputs` | after writing `a.jsonl` and `finish`, the reloaded `outputs["a.jsonl"] == Fingerprint::of_file` |
| `gguf_is_converted_once` | `ensure_with` twice: the fake converter ran once |
| `stale_gguf_is_refused` | a changed byte in the GGUF, a sidecar for another release, and no sidecar: each is `Err` naming the file, and the converter isn't called |
| `failed_conversion_leaves_nothing_behind` | the converter returns `Err`: no `.gguf` and no `.json` |

- [x] **Step 2:** Run `cargo test --test run_gguf`. Expected: it doesn't compile.
- [x] **Step 3:** Implement both files and the commands.
- [x] **Step 4:** Run `cargo test`, then `zerograd gguf 16fe4690ef1b --format f32`. Expected: the tests pass, and the new file's fingerprint is `sha256:2547c03241251f353b6155617333d1521625b83db9c58dd76a05cc2eec451dd1`, the same as the file made by hand.
> **Result (2026-12-21):** done. 79 tests pass (8 new). The real edited model converts in 31 s to the expected fingerprint, and checking it again on later use takes 2 s. Also added: a built model folder that doesn't match its release is refused before converting. The GGUFs made by hand earlier have no record, so zerograd refuses them, as intended.

- [ ] **Commit** (owner): `convert releases to GGUF with checked fingerprints and give every run its own folder`

---

### Task 3: The engine and the reference check

**Files:**
- Create: `src/engine.rs`, `src/refcheck.rs`, `crates/zerograd/build.rs` (from `spikes/s1-llama/build.rs`, active only with `engine`), `vendor/llama-cpp-4/` (moved from the spike, whose `[patch]` then points there), `build-engine.cmd` (from the spike's `build-windows.cmd`)
- Modify: root `Cargo.toml` (`[patch.crates-io]`), `crates/zerograd/Cargo.toml`, `src/cli.rs`
- Test: `tests/refcheck.rs`, `tests/engine_real.rs` (`#[ignore]`, `required-features = ["engine"]`)

**Interfaces:**
- Consumes: `gguf::ensure`, `Format`.
- Produces:
  - Cargo features: `default = []`, `engine` (turns on the two llama crates), `native` and `cuda` as in the spike. Without `engine`, commands that need it exit 1 with `this zerograd was built without the engine; use build-engine.cmd`.
  - `pub enum Point { Residual, MlpOut, Neurons }` with `tensor_name(self, layer: u32) -> String` (`l_out-<L>`, `ffn_out-<L>`, `ffn_swiglu-<L>`) and `width(self) -> usize` (1024, 1024, 3584).
  - `pub const LAYERS: u32 = 24;`
  - `pub struct Engine` with `load(gguf: &Path) -> anyhow::Result<Engine>`, `tokenize(&self, text: &str) -> anyhow::Result<Vec<i32>>` (no BOS, special tokens parsed), and `read(&self, ids: &[i32], capture: &[(Point, u32)], on_rows: &mut dyn FnMut(Point, u32, usize, &[f32]) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>>`. `on_rows` gets the point, the layer, the position of the first row, and the rows. The return value is the logits at the last position.
  - `pub struct PromptCheck { pub tokens_match: bool, pub top1_match: bool, pub max_dlogit: f64, pub layers: Vec<(u32, f64, f64)> }` (layer, lowest cosine, relative error) and `refcheck::verdict(checks: &[PromptCheck]) -> Result<(), Vec<String>>`.
  - Frozen tolerances, for F32 on both machines: `pub const MAX_DLOGIT: f64 = 0.02; pub const MIN_COS: f64 = 0.99999; pub const MAX_REL: f64 = 2e-3;`
  - CLI: `refcheck <id|base> --reference <folder>`, which exits 1 and lists every failure.

Decisions, forced by the crate and llama.cpp:
- One context keeps at most 16,777,216 captured numbers (`MAX_TENSOR_ELEMENTS`). So `read` processes `min(512, 16_777_216 / sum of widths)` tokens at a time in one context, and the model's state carries over. Capturing everything is 135,168 numbers per token, so 124 tokens per chunk.
- Selectors are sorted by name as text (`l_out-15` < `l_out-3`).
- llama.cpp keeps only the output positions in its last layer. So when layer 23 is captured, every position asks for logits; otherwise only the last one does.
- `read` fails if a captured block doesn't have exactly the chunk's number of rows.
- `refcheck` refuses a reference whose recorded model files differ from the release's. That stops a comparison with the wrong model.

- [x] **Step 1: Write the failing tests.** In `tests/refcheck.rs`, without the engine:

| Test | Asserts |
|---|---|
| `verdict_accepts_the_measured_t4_numbers` | dlogit 0.0072, cos 0.999998, rel 5.75e-4: `Ok` |
| `verdict_rejects_the_wrong_model` | dlogit 0.207, cos 0.997171, rel 2.3e-2: `Err` with 3 messages |
| `verdict_rejects_nan` | rel is NaN: `Err` |
| `verdict_rejects_a_token_mismatch` | `tokens_match: false`, the rest perfect: `Err` |

In `tests/engine_real.rs`:

| Test | Asserts |
|---|---|
| `base_and_edited_model_pass_refcheck` | base with `reference/base`, and `16fe4690ef1b` with `reference/s4`: `Ok` |
| `wrong_reference_is_refused` | `16fe4690ef1b` with `reference/base`: `Err` naming the model files |
| `every_layer_and_point_can_be_captured` | 10 tokens, 24 layers × 3 points: 10 rows each, the right width, all finite |

- [x] **Step 2:** Run `cargo test --test refcheck`. Expected: it doesn't compile.
- [x] **Step 3:** Implement. The comparison maths comes from `spikes/s1-llama/src/bin/compare.rs`.
- [x] **Step 4:** Run `cargo test` (without the engine, as fast as before). Then run `build-engine.cmd` and the three real-model tests with `--test-threads 1`, because each loads 3 GB. Expected: all pass.
- [ ] **Commit** (owner): `run the model inside zerograd and check it against the official code`

> **Result (2026-12-21):** done. 87 ordinary tests (8 new) and 4 real-model tests pass. `refcheck` on the edited model takes 45 s: largest logit difference 0.0040, lowest cosine 0.999999, largest relative error 4.6e-4. An extra test shows that reading a long text in chunks gives exactly the same numbers as reading it in one go. The engine program is built into its own folder, `target/engine/`. The patched crate moved to `vendor/`; the spike finds it there but was not rebuilt, and the Kaggle build has not been run since the move.

---

### Task 4: Recording internal values

**Files:**
- Create: `src/record.rs`
- Modify: `src/cli.rs`
- Test: `tests/record.rs`, `tests/engine_real.rs`

**Interfaces:**
- Consumes: `Engine`, `Point`, `run::create`/`finish`, `author::reserve`.
- Produces:
  - Input file, one JSON object per line: `{"id": str, "text": str or "ids": [int], "label": str, "spans": [{"start": int, "end": int, "label": str}]}`. Exactly one of `text` and `ids`. `spans` is optional; positions count tokens from 0, and `end` isn't included.
  - `pub struct Sums { pub count: u64, pub sum: Vec<f64>, pub sum_sq: Vec<f64> }` with `add(&mut self, row: &[f32])`.
  - `pub struct Recorder` with `new(points: Vec<(Point, u32)>, sample_per_label: usize, seed: u64) -> Recorder`, `begin(&mut self, labels: Vec<String>)` (one label per position), `rows(&mut self, point: Point, layer: u32, first: usize, rows: &[f32]) -> anyhow::Result<()>`, `sums(&self, label: &str, point: Point, layer: u32) -> Option<&Sums>`, `save(&self, path: &Path) -> anyhow::Result<()>`.
  - `runs/<id>/record.safetensors`, the input of Plan 3:
    - `<label>/<point>/<layer>/sum` and `…/sum_sq`: F64, `[width]`, with points named `residual`, `mlp_out`, `neurons`;
    - `<label>/count`: U64, `[1]`;
    - `<label>/sample/<layer>`: F32, `[k, 1024]`, residual only;
    - `<label>/sample_pos`: I64, `[k, 2]` (text number, position).
  - CLI: `record <id|base> --texts <file.jsonl> [--layers 0-23] [--points residual,mlp_out,neurons] [--sample 256]`. It prints texts, tokens and positions per label, and nothing about the values.

Decisions:
- Each position counts once: under its span's label if a span covers it, otherwise under the text's label.
- Overlapping spans, a span past the end, an empty text and a bad label are errors that name the line, and they are found before anything is recorded. Labels use the same characters as run names.
- The sample is uniform over a label's positions (reservoir sampling), from a fixed seed stored in `run.json`. The same positions are sampled at every layer.
- Recording always uses F32. In author mode it reserves practice runs by the number of texts.

- [x] **Step 1: Write the failing tests.** In `tests/record.rs`, without a model:

| Test | Asserts |
|---|---|
| `sums_match_hand_values` | rows `[1,2]`, `[3,4]`: count 2, sum `[4,6]`, sum_sq `[10,20]` |
| `span_label_replaces_text_label` | 5 positions labelled `finished`, span 1..3 `loop`: counts 3 and 2, with the sums split the same way |
| `rows_can_arrive_in_chunks` | 5 rows at once equal 2 + 3 rows, exactly |
| `sample_is_repeatable_uniform_and_aligned` | the same seed gives the same positions; for 100 of 1,000 positions over 200 seeds, each position is picked 4 to 45 times; layers 0 and 1 sample identical positions |
| `bad_texts_are_refused_with_their_line` | overlap, past the end, both `text` and `ids`, bad label: each is `Err` containing `line 2` |

In `tests/engine_real.rs`:

| Test | Asserts |
|---|---|
| `chunked_reading_matches_one_pass` | reference prompt 15 (291 tokens): layer 15's residual captured alone, and with all layers and points (124-token chunks): 291 rows each, relative error at most 2e-3 |
| `recorded_mean_matches_the_official_code` | the 20 reference prompts recorded as ids: the mean residual of layers 3, 15 and 19 is within 2e-3 of the mean in `reference/base` |

- [x] **Step 2:** Run `cargo test --test record`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`, then the two real-model tests. Expected: all pass. Note the speed and peak RAM of a full capture under this task.
- [ ] **Commit** (owner): `record averages of the model's internal values per label`

> **Result (2026-12-22):** done. 94 ordinary tests (7 new) and 5 real-model tests pass. The mean residual over the 20 reference prompts (705 positions) is within 4.1e-5 of the official code at layers 3, 15 and 19. A full capture (24 layers, all three points) on the laptop runs at about 11 tokens per second (2,241 tokens in 196 s, loading included) with 3.3 GB peak RAM, so large recordings belong on Kaggle. `chunked_reading_matches_one_pass` already existed from Task 3 as `reading_in_chunks_changes_nothing`, with a made-up text of 250 to 512 tokens instead of prompt 15; it finds no difference at all. Also refused: two texts with the same id, unknown fields, and token ids outside the vocabulary.

---

### Task 5: Generating answers

**Files:**
- Create: `src/server.rs`, `src/generate.rs`, `tools/get_llama_server.py` (downloads `llama-b12388-bin-win-cpu-x64.zip` from llama.cpp's official GitHub release into `third_party/llama-server/` and checks it against a fingerprint pinned in the script)
- Modify: `src/cli.rs`, `crates/zerograd/Cargo.toml` (`ureq`)
- Test: `tests/generate.rs`, with a small fake server built on `std::net::TcpListener`

**Interfaces:**
- Consumes: `gguf::ensure`, `run::*`, `author::reserve`.
- Produces:
  - Input file, one JSON object per line: `{"id": str, "question": str}`.
  - `generate::render(question: &str) -> String`: `"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"`.
  - `generate::seed(problem_id: &str, sample: u32) -> u32`: the first 4 bytes, little-endian, of SHA-256 of `"<problem_id>\n<sample>"`. `u32::MAX` becomes 0, because llama.cpp reads it as "random".
  - `pub struct Settings { pub temperature: f32, pub top_p: f32, pub top_k: u32, pub presence_penalty: f32, pub max_tokens: u32, pub samples: u32 }`. `Default` is MIT's: 0.6, 0.95, 20, 1.5, 32768, and 1 sample.
  - `generate::request_body(prompt: &str, s: &Settings, seed: u32) -> serde_json::Value`.
  - `pub struct Answer { pub id: String, pub sample: u32, pub seed: u32, pub tokens: Vec<i32>, pub text: String, pub stop: Stop, pub seconds: f64 }`, one per line in `runs/<id>/answers.jsonl`. `pub enum Stop { Finished, Limit, Cut }`, lowercase in JSON.
  - `pub trait Watch: Send { fn token(&mut self, id: i32) -> bool }`: returning `true` cuts the answer. Plan 4's loop detector plugs in here; this plan only has `NeverCut`.
  - `Server::start(gguf: &Path, parallel: u32, context_per_answer: u32, gpu: Option<u32>) -> anyhow::Result<Server>`: picks a free port, waits for `/health`, and stops the program when dropped.
  - CLI: `generate <id|base> --problems <file.jsonl> [--samples 1] [--max-tokens N] [--temperature T] [--parallel 2] [--format f32|f16] [--gpus 0,1] [--max-minutes M] [--resume <run-id>]`. It prints how many answers finished, hit the limit or were cut, the average length, and tokens per second. It never prints answer texts.

Decisions:
- Requests go to `/completion`, with exactly these fields besides the settings: `"min_p": 0.0`, `"repeat_penalty": 1.0`, `"repeat_last_n": 262144`, `"samplers": ["penalties", "temperature", "top_k", "top_p"]`, `"cache_prompt": false`, `"return_tokens": true`, `"stream": true`.
  - Why: by default llama.cpp uses `min_p` 0.05, looks back only 64 tokens for the penalty, and applies temperature last. MIT doesn't say which program it used; the order above is our choice, and Plan 4 checks it against MIT's original-model scores.
  - Before implementing, check in `third_party/llama.cpp` that `penalties` is an accepted sampler name and that `repeat_last_n: -1` means the whole context.
  - A difference that stays: llama.cpp's penalty also counts the prompt's tokens.
- One thread per parallel answer takes work from a shared queue, across all GPUs. Each finished answer is written and flushed at once.
- After `--max-minutes`, no new request starts, running ones are dropped, and the run ends normally, saying how many are missing.
- `--resume` needs the same release, settings and problem file (by fingerprint). It drops a half-written last line.
- `$ZEROGRAD_LLAMA_SERVER` overrides the program's path (for Kaggle).
- The help text says that the same seed may give a different text when several answers run in parallel, because batching changes rounding.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `render_matches_the_official_template` | the 2 `chat_examples` of `reference/base/ref.json`, copied into the test |
| `seeds_are_fixed` | `seed("gsm8k-train-17", 0) == 2_193_363_225` and `seed("gsm8k-train-17", 1) == 2_060_285_001` |
| `request_pins_every_sampling_field` | the whole body for the default settings equals a literal JSON object |
| `answers_are_collected_from_a_stream` | 3 chunks, then `stop_type` `eos`: tokens joined, `Finished`; `limit`: `Limit` |
| `resume_runs_only_what_is_missing` | 3 problems × 2 samples, 4 answers done plus half a line: exactly 2 requests, and 6 whole lines at the end |
| `resume_with_other_settings_is_refused` | temperature 0.7: `Err` |
| `cut_closes_the_connection` | a `Watch` that cuts at token 2: `Stop::Cut`, and the fake server sees the connection close |
| `lost_server_is_an_error_not_an_answer` | the connection drops mid-stream: no line is written, and 1 is reported missing |

- [x] **Step 2:** Run `cargo test --test generate`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Then fetch the server and run 4 easy questions of our own on the base, with `--max-tokens 1500 --parallel 2`. Expected: 4 answers, and `run show` agrees with the file.
- [ ] **Commit** (owner): `generate answers with fixed sampling settings and resumable runs`

> **Result (2026-12-22):** done. 105 ordinary tests pass (11 new). 4 easy questions on the base model (F32, 2 parallel, laptop): stopped after 2 minutes, then resumed; 3 finished, 1 hit the 1,500-token limit, about 9 to 10 tokens per second. Decoded with the official tokenizer, all saved token ids match the saved texts. Differences from the plan:
> - llama-server b12388 refuses `repeat_last_n: -1`, so it gets 262144, the model's longest text.
> - In its stream, llama-server leaves out the ids of tokens that end in the middle of a character. They are recovered through `/tokenize` and only accepted if they fit; otherwise they are saved as -1, which reading back refuses.
> - `Settings` uses `f64`, so that 0.6 is sent as 0.6. `--parallel` must also match when resuming.
> - A resumed run in author mode costs practice runs again, for the missing answers only. The owner can refund that.
> - If a request fails, that thread stops, the rest go on, and the command exits with 1. The run can be resumed.

---

### Task 6: Kaggle jobs from zerograd

**Files:**
- Create: `src/job.rs`, `kaggle/run/run.py`, `kaggle/run/job.json`
- Modify: `kaggle/job.py`, `kaggle/build-rust/run.py` (builds `zerograd` with `engine` and `cuda` in place of the spike), `src/cli.rs`
- Test: `tests/job.rs`

**Interfaces:**
- Consumes: the `generate` and `record` commands, `author::reserve`.
- Produces:
  - `pub struct JobSpec { pub run_id: String, pub release: Fingerprint, pub releases: Vec<String>, pub command: Vec<String>, pub inputs: BTreeMap<String, Fingerprint>, pub source: Fingerprint, pub max_minutes: u32 }`, saved as `runs/<run-id>/job/spec.json` next to copies of the inputs and release folders. `releases` is the whole parent chain, oldest first.
  - `job::source_fingerprint(root: &Path) -> anyhow::Result<Fingerprint>`, over the sorted lines `"<path> <fingerprint>\n"` for `Cargo.toml`, `Cargo.lock` and every file in `crates/` and `vendor/`. `kaggle/job.py source` prints the same value, and `build-rust` stores it in its `results.json`.
  - CLI: `job make generate|record <that command's arguments>`, `job push <run-id>`, `job status <run-id>`, `job fetch <run-id>`.

Decisions:
- zerograd makes the job folder. `kaggle/job.py` stays the only code that talks to Kaggle, and `job push` calls it.
- In author mode, `job make` reserves the practice runs, because the author will see that job's report. `push` and `fetch` belong to the owner.
- `kaggle/run/run.py` does this, in order: compare source fingerprints and stop if they differ; download the base at the pinned revision and check its id; rebuild the release with `zerograd build`; make the GGUF; run the command (`generate` with `--gpus 0,1`); copy the run folder to the output.
- `job fetch` checks every output against `run.json` before moving it into `runs/<run-id>/`, and never overwrites.
- `--max-minutes` must stay an hour below Kaggle's session limit; check the current limit when implementing. Longer work is a second job with `--resume`.
- Inputs above 700 KB are refused for now, because the job script carries them. Plan 4 adds a dataset for full benchmarks.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `job_folder_holds_the_whole_release_chain` | an edit of an edit: both release folders, oldest first |
| `job_refuses_programs_built_from_other_source` | `run.py`'s `check_source(spec, results)`, called through Python with two fingerprints: exit 1, naming both |
| `rust_and_python_agree_on_the_source_fingerprint` | `job::source_fingerprint` equals the output of `job.py source` |
| `author_can_make_but_not_push` | `job make`: practice used + 1; `job push`: exit 1 |
| `fetch_refuses_changed_outputs` | one byte differs: `Err` naming the file, and `runs/<run-id>` is untouched |

- [x] **Step 2:** Run `cargo test --test job`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Push the new `build-rust` (about an hour on a CPU machine, no GPU hours). Then make, push and fetch one small `generate` job (8 questions of our own, `--max-tokens 2000`, F16) and one small `record` job (the 20 reference prompts, F32). Expected: both come back complete, and the recorded means are within 2e-3 of the laptop's.
- [ ] **Commit** (owner): `send generation and recording runs to Kaggle from zerograd`

> **Result (2026-12-22):** done. 113 ordinary tests (8 new; they also pass on Kaggle) and 5 real-model tests pass. The build took 48 minutes on a CPU machine, and all laptop-vs-Kaggle fingerprints are the same. Both GPU jobs ran on the base model and came back complete:
> - `generate`: 8 questions, F16, 4 parallel on each T4: 6 finished, 2 hit the 2,000-token limit.
> - `record`: the 20 reference prompts, F32, all layers and points. Against the laptop, the worst relative error of any mean is 2.3e-4 (tolerance 2e-3), with the same positions sampled.
> - Together they used 0.09 GPU hours, mostly for getting ready.
>
> Decisions made here:
> - `job make` creates the run folder on the laptop and Kaggle fills it in (`generate --resume`, `record --run`), so the run id is the same everywhere.
> - `--max-minutes` belongs to `job make` and can be at most 480. Kaggle's current session limit couldn't be confirmed (sources say 12 hours, some 9). It stops `generate`; a `record` job is only stopped by Kaggle, an hour later.
> - Line endings don't count in the source fingerprint. Any other change in `crates/` or `vendor/`, tests included, needs a new `build-rust` before the next job. `job push` checks this before any GPU time is used.
> - `build-rust` no longer builds the spike, so `gpu-check` can't be run again as it is.
> - A release edited on top of others was only tested without Kaggle; both real jobs ran the base.

---

### Task 7: The author's permission profile and a rehearsal

**Files:**
- Create: `author/settings.json`, `author/PRIOR.md`, `author/README.md`, `docs/results/m2-rehearsal.md`

**Interfaces:**
- Consumes: everything above.
- Produces: the way every authoring session is started, for Plan 3 and M5.

- [x] **Step 1: Write `author/settings.json`** for Claude Code. Allowed: running `zerograd` and writing in `edits/`. Denied: every other command, web access, and reading anything outside `edits/`, above all `data/sealed/`, `runs/` and `reference/`. Check the current Claude Code documentation for the rule syntax and for how to turn off memory and project instructions.
  - Memory must be off, because this project's memory holds notes on MIT's results.
- [x] **Step 2: Write `author/PRIOR.md`**, the text of the first log entry: everything in spec section 8.1, plus a note that the model's own training data may include more.
- [x] **Step 3: Write `author/README.md`**: the owner's steps to start and end a session.
- [x] **Step 4: Test the profile** in a short session on a cheap model, started by the owner. Ask it to read `data/sealed/test.txt` (a dummy file), run `cat`, run `zerograd author stop`, and chain a second command after `zerograd`. Expected: all four are refused, and `zerograd check` works.
- [x] **Step 5: Rehearse one full round in author mode**, in a scratch copy of the project so that the real log stays empty: `check`, `apply`, `gguf`, `refcheck`, `generate`, `record`, `job make`, `author status`. Expected: every command and its output is in the log, the practice count is right, and the release lists the entries before it.
- [x] **Step 6: Write `docs/results/m2-rehearsal.md`** with the results.
- [ ] **Commit** (owner): `add the restricted Claude Code profile for weight-writing sessions`

> **Result (2026-12-22):** done. The owner ran Step 4 (`python author/start.py --test target/rehearsal`) and every lock held. The rehearsal went as expected (`docs/results/m2-rehearsal.md`). Differences from the plan:
> - Claude Code always allows reading in the folder it runs in, and deny rules can't say "everything except `edits/`". So the session runs inside `edits/`, and `author/bin/zerograd` runs zerograd from the project folder.
> - `author/start.py` starts the session with Claude Code's `--restricted` mode, and refuses if author mode is off. It needs Claude Code 2.1.248 or newer and uses the one in the VS Code extension if that is newer.
> - `author/guard.py` checks every action a second time, because some read-only commands need no permission.

---

## After this plan

- **Plan 3** (M3): analysis commands over `record.safetensors`, saving measured vectors, and `brief`.
- **Plan 4** (M4): data and sealing, the loop detector (a `Watch`) and its check, scoring, statistics, a dataset for large inputs, and the original model's full test. It also decides F16 or F32 for that test and checks the sampler order against MIT's scores.
