# zerograd Plan 1: foundation and engine checks — Implementation Plan

> **For agentic workers:** since 2026-12-18 Claude implements this plan task by task (the owner's decision), runs the tests, and afterwards explains every file to the owner in plain words. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a laptop toolkit that can list Qwen3.5-0.8B's tensors, check and apply `.zg` edits, and make releases with fingerprints, plus four spikes that prove llama.cpp can run, read and check the model.

**Architecture:** a Cargo workspace with one crate, `crates/zerograd` (library plus CLI). Model files are memory-mapped and never re-serialised: an edited model is a byte copy of the base with the patched elements overwritten, so an empty edit is bit-identical by construction. The spikes are throwaway crates and scripts under `spikes/` and `tools/`, and each one ends with a `RESULT.md` that feeds Plans 2–4.

**Tech Stack:** Rust (stable, MSVC on Windows), `safetensors`, `memmap2`, `half`, `sha2` + `hex`, `serde` + `serde_json`, `pest` + `pest_derive`, `clap`, `anyhow`, `chrono`, `tempfile` (tests); `llama-cpp-4` (spikes); Python only for the official reference and llama.cpp's converter.

**Spec:** [docs/superpowers/specs/2026-11-29-zerograd-design.md](../specs/2026-11-29-zerograd-design.md). This plan covers milestones M0 (spikes S1–S4) and M1 (spec sections 7.1–7.3).

**How we work through it:** one task at a time. You write the code; in a code-help session I explain the task, answer questions and review your code against its tests. S4 is placed after M1 because it converts a model that M1's `apply` produces.

## Global Constraints

- "Code: written by the owner, in Rust. Existing libraries are reused; only what doesn't exist gets written. Python only where the existing tool is Python."
- "Gradients, training or automated search for good edits anywhere in the authoring path" is an anti-goal; no training or autograd crate may be a dependency (test in Task 1).
- Model: Hugging Face `Qwen/Qwen3.5-0.8B`, safetensors, BF16. "One safetensors file, 1.75 GB."
- "Weights are stored as [out, in], so `down_proj.weight` is 1,024 × 3,584 and column *j* is what neuron *j* writes."
- Edit files: extension `.zg`. "Every statement is followed by a `why:` line." "One bad line rejects the whole file." "No arithmetic or loops; the only names are vectors declared in the file." "Indices count from 0, and `a:b` covers `a` up to but not including `b`, as in Python." "Statements apply in order." "The file states its parent (`base` or a release id) and its author (model and effort)."
- New values: "computes new values in f32 from the parent's weights, rounds them to BF16 (the base type; round to nearest, ties to even)".
- Labels: `typed` or `measured` for edits ("*measured* if it uses any measured vector, otherwise *typed*"), `external` or `trained` for imports.
- Release id: "fingerprint of the parent id plus the patch fingerprint"; "the creation time (not part of the id)"; release records are "never changed after creation".
- Required tests from the spec: "an empty edit gives a file identical to the base; apply then reverse gives the base; the same edit on the laptop and on Kaggle gives the same release id and file fingerprint; after `remove`, the listed columns have almost no component along `v̂` (BF16 rounding only)".
- "Vision and multi-token-prediction tensors are listed but can't be edited."
- Laptop: "16 GB RAM (often about 90 % used)". Memory-map model files and never hold a second full copy of the model in RAM.
- "One pinned llama.cpp version for everything." GGUF: "F16 on Kaggle (no BF16 on T4s); BF16 or F32 on the laptop".
- Fingerprints are written `sha256:<64 lowercase hex>`; the short form is the first 12 hex characters.

## Review Focus

1. **Edit files saved on Windows** with CRLF line endings or a UTF-8 BOM must parse exactly like LF files. Test: Task 6, `crlf_and_bom_parse_like_lf`.
2. **A `remove` or `add` with an all-zero vector** must be refused with its line number, not turn weights into NaN. Test: Task 7, `zero_vector_is_refused`.
3. **A weight written by two statements:** the patch's old value is the parent's value, not the in-between one, and reversing restores the parent exactly. Test: Task 8, `same_weight_twice_keeps_the_parent_value_as_old`.
4. **A base file or measured vector whose bytes changed** since it was fingerprinted must be refused, never silently used. Tests: Task 1, `base_verify_detects_changed_file`; Task 7, `changed_measured_vector_is_refused`.
5. **Non-finite numbers** (`inf`, `NaN`, a literal like `1e39` that overflows f32, or a result that overflows) must be refused with the line number. Tests: Task 6, `non_finite_and_arithmetic_are_rejected`; Task 8, `non_finite_results_are_refused`.

---

### Task 1: Workspace, fingerprints and the base model

**Files:**
- Create: `Cargo.toml` (workspace: `members = ["crates/zerograd"]`, `exclude = ["spikes"]`), `.gitignore` (`target/`, `models/`, `reference/`, `tools/.venv/`, `third_party/`), `crates/zerograd/Cargo.toml`, `crates/zerograd/src/main.rs`, `crates/zerograd/src/lib.rs`, `crates/zerograd/src/fingerprint.rs`, `crates/zerograd/src/base.rs`
- Test: `crates/zerograd/tests/base.rs` (+ unit test in `fingerprint.rs`)

**Interfaces:**
- Produces:
  - `pub struct Fingerprint(String)` with `of_bytes(&[u8]) -> Fingerprint`, `of_file(&Path) -> anyhow::Result<Fingerprint>`, `as_str(&self) -> &str`, `short(&self) -> &str`; derives `Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash`; implements `Display`, `FromStr` (accepts only `sha256:` + 64 lowercase hex), and serde as a plain string.
  - `pub struct BaseModel { pub dir: PathBuf /* relative to root */, pub files: BTreeMap<String, Fingerprint>, pub id: Fingerprint }`, serde.
  - `pub fn init_base(root: &Path, dir: &Path) -> anyhow::Result<BaseModel>`: hashes every regular file directly inside `dir` (no subfolders, so `hf download`'s `.cache/` is skipped) and writes `root/models/base.json`.
  - `pub fn load_base(root: &Path) -> anyhow::Result<BaseModel>`
  - `pub fn verify_base(root: &Path, base: &BaseModel) -> anyhow::Result<()>`: re-hashes every file; the error names each file that differs or is missing.
  - The base id is `Fingerprint::of_bytes` of the lines `"<name> <fingerprint>\n"`, sorted by name.
  - CLI: `zerograd base init <dir>` prints the file count and the base id.

- [ ] **Step 1: Set up.** Install Rust with rustup (stable, `x86_64-pc-windows-msvc`). Download the base model into `models/base/`: all files of `Qwen/Qwen3.5-0.8B`, with `hf download Qwen/Qwen3.5-0.8B --local-dir models/base` if Python is installed, or from the website. Write down the repository's commit (revision) and use that same revision everywhere, Kaggle included; otherwise the base id can differ between machines.

- [ ] **Step 2: Write the failing tests**

```rust
// src/fingerprint.rs
#[test]
fn fingerprint_of_known_bytes() {
    let f = Fingerprint::of_bytes(b"abc");
    assert_eq!(f.as_str(), "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(f.short(), "ba7816bf8f01");
    assert!("sha256:XYZ".parse::<Fingerprint>().is_err());
}

// tests/base.rs
use zerograd::{base::*, fingerprint::Fingerprint};

fn setup() -> (tempfile::TempDir, std::path::PathBuf, BaseModel) {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("models/base");
    std::fs::create_dir_all(dir.join(".cache")).unwrap();
    std::fs::write(dir.join("a.txt"), b"one").unwrap();
    std::fs::write(dir.join("b.txt"), b"two").unwrap();
    let base = init_base(root.path(), &dir).unwrap();
    (root, dir, base)
}

#[test]
fn base_init_records_every_file_and_a_stable_id() {
    let (root, _dir, base) = setup();
    assert_eq!(base.files.len(), 2);
    assert_eq!(base.files["a.txt"], Fingerprint::of_bytes(b"one"));
    assert_eq!(load_base(root.path()).unwrap().id, base.id);
}

#[test]
fn base_verify_detects_changed_file() {
    let (root, dir, base) = setup();
    std::fs::write(dir.join("b.txt"), b"twO").unwrap();
    assert!(verify_base(root.path(), &base).unwrap_err().to_string().contains("b.txt"));
}

#[test]
fn no_training_crates_in_lockfile() {
    let lock = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock")).unwrap();
    for name in ["tch", "burn-autodiff", "burn-train", "dfdx", "candle-optimisers"] {
        assert!(!lock.contains(&format!("name = \"{name}\"")), "{name} must not be a dependency");
    }
}
```

- [ ] **Step 3: Run them to make sure they fail.** Run `cargo test -p zerograd`. Expected: compile errors (`cannot find function init_base`).

- [ ] **Step 4: Implement** `fingerprint.rs` with `sha2` and `hex` (`of_file` streams the file in chunks; never read 1.75 GB at once), `base.rs`, and the `base init` subcommand in `main.rs` (clap derive).

- [ ] **Step 5: Run the tests.** Run `cargo test -p zerograd`. Expected: all pass.

- [ ] **Step 6: Run it on the real model.** Run `cargo run --release -p zerograd -- base init models/base`. Expected: a file count of about 10 and a base id. Keep a note of the id.

- [ ] **Commit** (you run git): `feat: workspace, fingerprints and base model record`

---

### Task 2: Spike S1 — llama.cpp from Rust on the laptop

**Files:**
- Create: `spikes/s1-llama/Cargo.toml` (standalone crate), `spikes/s1-llama/src/main.rs`, `spikes/s1-llama/RESULT.md`

**Interfaces:**
- Produces, in `RESULT.md`, used by Tasks 4, 11 and 12 and by Plan 2:
  - the crate and its version;
  - the bundled llama.cpp version (build number or commit), which becomes **the pinned llama.cpp version**;
  - the exact names of the graph tensors at layer 15 (all names ending in `-15`);
  - the prompt string that turns thinking on;
  - CPU tokens per second;
  - peak RAM.

- [ ] **Step 1: Install the build tools.** You need the Visual Studio Build Tools (C++ workload), CMake and LLVM, because bindgen needs libclang. Set `LIBCLANG_PATH` to LLVM's `bin` folder if the build can't find it.

- [ ] **Step 2: Get a GGUF for this spike only.** Download the BF16 file of a Qwen3.5-0.8B GGUF repository (for example `unsloth/Qwen3.5-0.8B-GGUF`; F16 is fine too) into `models/gguf/`. From Task 11 on, we convert our own.

- [ ] **Step 3: Build.** Add `llama-cpp-4` (latest) and start from the crate's own examples. Run `cargo build --release`. Expected: it builds. Record the build time.

- [ ] **Step 4: Load the model.** Print the model's layer count and hidden size. Expected: `24` and `1024`.

- [ ] **Step 5: Generate with thinking on.** Build the prompt from the model's own chat template (`models/base/` holds the template file; note the exact string you produced). Generate 300 tokens greedily for "What is 17 × 23?". Expected: a thinking section that closes with `</think>` before the answer. Record the tokens per second.

- [ ] **Step 6: Capture.** Using the crate's tensor-capture module, capture every tensor whose name ends in `-15` for a short prompt. Print each name with its shape, then the residual-stream output of layer 15 (likely `l_out-15`) for the last token: its first 8 values and its L2 norm.

- [ ] **Step 7: Write `RESULT.md`** with everything listed under Produces, plus any errors.
  - If any step fails with `llama-cpp-4`, repeat it with `llama-cpp-2`, using `llama-cpp-sys-2` for the eval callback, and record the result.
  - If both crates fail, stop and bring `RESULT.md` to a session (the design's fallback: llama.cpp's own eval-callback tool).

- [ ] **Commit** (you run git): `spike: S1 llama.cpp from Rust`

---

### Task 3: Spike S3a — reference numbers from the official Qwen code

**Files:**
- Create: `tools/reference/dump_reference.py`, `tools/reference/prompts.json`, `tools/reference/requirements.txt` (pinned `transformers` version that supports `qwen3_5`, CPU `torch`, `safetensors`)

**Interfaces:**
- Produces `reference/<name>/ref.safetensors` and `reference/<name>/ref.json`.
  - For each prompt *p* (0–19), `ref.safetensors` holds:
    - `p<p>/ids` (I64, `[n]`);
    - `p<p>/logits` (F32, `[248320]`, last position);
    - `p<p>/h3`, `p<p>/h15`, `p<p>/h19` (F32, `[n, 1024]`).
  - `ref.json` holds the prompt texts, the model folder's file fingerprints, the `transformers` and `torch` versions, and `chat_examples`: two questions rendered by the official template with thinking on.
- `h<L>` is the output of layer L counted from 0, which is `hidden_states[L + 1]` in Hugging Face (index 0 is the embeddings). Layer 23 is not used, because the last entry may already include the final norm.

- [ ] **Step 1: Write `prompts.json`.** It holds 20 fixed prompts:
  - 6 short maths questions;
  - 4 chat messages;
  - 3 pieces of code;
  - 2 non-English sentences;
  - 1 text of about 300 tokens;
  - 4 prompts already rendered in thinking format.

- [ ] **Step 2: Write `dump_reference.py --model <folder or hub id> --out reference/<name>`.**
  - Load the model in float32 on the CPU with the text model class that `transformers` uses for `qwen3_5`, and set `output_hidden_states=True`.
  - Render `chat_examples` with `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=True, tokenize=False)`, then save the outputs listed under Produces.

- [ ] **Step 3: Run it in a Kaggle CPU session** (the laptop's free RAM is too small for f32). Use `--model Qwen/Qwen3.5-0.8B --out reference/base` with the revision from Task 1 (add a `--revision` option), and download the output folder to the laptop.

- [ ] **Step 4: Check the output.** Print every key and shape. Expected: 20 prompts, each with ids `[n]`, logits `[248320]`, and three `[n, 1024]` layer tensors. `ref.json` lists the 20 prompts and 2 chat examples.

> **Result (2026-12-20):** done. transformers 5.27.1 (`Qwen3_5ForConditionalGeneration`, float32, CPU), run on Kaggle with torch 2.11.0+cpu and Python 3.13 through `tools/reference/kaggle_push.py`. Layer outputs are taken with forward hooks, and `hidden_states[L + 1]` was confirmed to be identical for all 20 prompts and all three layers. The 12 downloaded model files match `models/base.json`. The modelling code confirms that layer norms are applied as `1 + w`, and that `linear_attn.norm` uses plain `w`. Output: `reference/base/` (28.5 MB). The laptop had only 1.6 GB of RAM free, so there was no local run.

- [ ] **Commit** (you run git): `spike: S3a reference dump script`

---

### Task 4: Spike S3b — compare llama.cpp with the reference

**Files:**
- Create: `spikes/s1-llama/src/bin/compare.rs`
- Modify: `spikes/s1-llama/RESULT.md` (new "S3" section)

**Interfaces:**
- Consumes: from Task 2, the capture names (layers 3, 15 and 19) and the working crate; from Task 3, `reference/base/`.
- Produces, in `RESULT.md`, the measured differences per prompt. Plan 2 freezes the tolerances from these numbers ("Tolerances are set after the first measurement, then frozen").

- [ ] **Step 1: Check the tokenizer.** For each prompt, tokenize its text with llama.cpp and compare the result with `p<p>/ids`. Record every mismatch.

- [ ] **Step 2: Compare the values.**
  - Feed each prompt's reference ids directly to llama.cpp, so the tokenizers can't interfere, and capture the outputs of layers 3, 15 and 19 plus the final logits.
  - Per prompt, report:
    - whether the top-1 token matches;
    - the largest |Δlogit|;
    - per layer, the minimum cosine over positions and ‖Δ‖/‖ref‖.

- [ ] **Step 3: Run** `cargo run --release --bin compare -- models/gguf/<file>.gguf reference/base`. Expected with BF16 on the CPU: the top-1 token matches on all 20 prompts, and the cosine is above 0.999 at every layer.
  - If the cosine is far lower at every layer, suspect the layer mapping first: llama.cpp's layer *L* must line up with the reference's `h<L>`.
  - If it drops at one layer, record that layer as a possible llama.cpp bug.

- [ ] **Step 4: Record** the table and the proposed tolerances in `RESULT.md`.

> **Result (2026-12-20):** done. 20/20 tokenizer and top-1 matches. Lowest cosine 0.9997 with BF16 and 0.999999 with F32; largest |dlogit| 0.14 with BF16 and 0.0044 with F32. Proposed tolerances (F32, CPU): |dlogit| ≤ 0.02, cos ≥ 0.99999, rel ≤ 2e-3. The capture API needs its selectors sorted by name. See `spikes/s1-llama/RESULT.md`, section S3.

- [ ] **Commit** (you run git): `spike: S3b compare llama.cpp with reference`

---

### Task 5: Model files — tensor list and reading values

**Files:**
- Create: `crates/zerograd/src/context.rs`, `crates/zerograd/src/model.rs`, `crates/zerograd/tests/common/mod.rs`, `crates/zerograd/tests/inventory.rs`
- Modify: `crates/zerograd/src/lib.rs`, `crates/zerograd/src/main.rs` (subcommand `inventory`)

**Interfaces:**
- Consumes: `BaseModel`, `load_base`, `Fingerprint` (Task 1).
- Produces:
  - `pub const TEXT_PREFIX: &str`, `VISION_PREFIX`, `MTP_PREFIX`: the real prefixes, copied from Step 1.
  - `#[derive(Debug, Clone, PartialEq)] pub struct TensorEntry { pub full_name: String, pub short_name: Option<String>, pub shape: Vec<usize>, pub dtype: safetensors::Dtype, pub role: String, pub editable: bool, pub file: String, pub data_start: u64 }`. Here `data_start` is the absolute byte offset of the tensor's first element in `file`: 8 + header length + the start of `data_offsets`. Read the header with `safetensors::SafeTensors::read_metadata`; never parse the JSON by hand.
  - Short name rule: `short_name` is the full name minus `TEXT_PREFIX` and minus a trailing `.weight`. It is `None` (not editable) for vision, MTP and unknown names. Two names mapping to one short name is an error.
  - `pub struct Inventory`, built with `pub fn from_dir(dir: &Path) -> anyhow::Result<Inventory>` (reads every `*.safetensors` file in `dir`), with `pub fn entries(&self) -> &[TensorEntry]` (sorted by full name) and `pub fn resolve(&self, name: &str) -> Option<&TensorEntry>`, which accepts a short or full name.
  - `pub struct ModelBytes` (memory-mapped with `memmap2`), with:
    - `open(dir: &Path, inv: &Inventory) -> anyhow::Result<ModelBytes>`;
    - `open_base(ctx: &Context) -> anyhow::Result<ModelBytes>`;
    - `get_bits(&self, e: &TensorEntry, flat: u64) -> u16`;
    - `get_f32(&self, e: &TensorEntry, flat: u64) -> f32`;
    - `column(&self, e: &TensorEntry, j: usize) -> Vec<f32>`.
    - Flat index of element (r, c) in a `[rows, cols]` tensor = `r * cols + c`.
  - `pub struct Context { pub root: PathBuf, pub base: BaseModel, pub inventory: Inventory }`, with `open(root: &Path) -> anyhow::Result<Context>`, `releases_dir()` (`root/releases`), `runs_dir()` (`root/runs`) and `built_dir()` (`root/models/built`).
  - CLI: `zerograd inventory [--filter <text>]` prints one line per tensor: name, shape, dtype, role.
  - Test fixture `tests/common/mod.rs`:
    - `pub struct Tiny { _tmp: TempDir, pub ctx: Context }` and `pub fn tiny() -> Tiny`;
    - `pub fn write_edit(t: &Tiny, name: &str, text: &str) -> PathBuf` (writes `root/edits/<name>.zg`);
    - `pub fn full(short: &str) -> String` (`TEXT_PREFIX + short + ".weight"`);
    - `pub fn poke_bf16(file: &Path, e: &TensorEntry, flat: u64, value: f32)`.
    - `pub fn fixture_tensors() -> Vec<(String, Vec<usize>, Vec<f32>)>`: the six tensors below (full names, shapes, values).
    - `pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)])`: writes them as BF16. `tiny()` uses both.
    - `pub fn copy_base(t: &Tiny, to: &Path)`: copies every file of `models/base/` into `to`.
    - `tiny()` writes `root/models/base/` with `config.json` (`{"fixture": true}`), `tokenizer.json` (`{}`) and `model.safetensors`, then runs `init_base`.
    - `model.safetensors` holds six BF16 tensors, and element *k* of every tensor is `bf16(0.01 * (k + 1))`:

      | Tensor | Shape |
      |---|---|
      | `TEXT_PREFIX + "embed_tokens.weight"` | `[8, 4]` |
      | `"layers.0.input_layernorm.weight"` | `[4]` |
      | `"layers.0.mlp.up_proj.weight"` | `[6, 4]` |
      | `"layers.0.mlp.down_proj.weight"` | `[4, 6]` |
      | `VISION_PREFIX + "blocks.0.attn.qkv.weight"` | `[3, 3]` |
      | `MTP_PREFIX + "layers.0.mlp.down_proj.weight"` | `[4, 6]` |

- [ ] **Step 1: Read the real names.** Print every tensor name in `models/base/model.safetensors`. A throwaway `main` that calls `read_metadata` is fine. Copy the text, vision and MTP prefixes into the three constants, and write the role table from the real names. It covers: embeddings (tied, so also the output matrix), the two norms per layer, MLP gate/up/down (down: "column j = what neuron j writes"), gated attention parts, Gated DeltaNet parts, the final norm, vision ("not editable"), MTP ("not editable") and other.

  - **Found in Step 1 (2026-12-18):**
    - The prefixes are `model.language_model.`, `model.visual.` and `mtp.`. There are 488 tensors in all: 320 text, 153 vision and 15 MTP.
    - Not everything is BF16: the 18 `linear_attn.A_log` and 18 `linear_attn.norm.weight` tensors are **F32**.
    - Edits round to BF16 and patches store BF16 bits, so F32 tensors are listed but **not editable** in Plan 1 (`editable` = text and BF16). A later plan must decide how F32 edits work before Direction B (DeltaNet) needs `A_log`.
    - The layer RMSNorm gains (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm` and the final `norm`) are stored centred on 0, so the model likely applies them as `1 + w`. `linear_attn.norm` is plain `w`. Task 3 confirms both.

- [ ] **Step 2: Write the failing tests** (`tests/inventory.rs`)

```rust
mod common;
use zerograd::{context::Context, model::*};
use half::bf16;

#[test]
fn inventory_lists_tensors_with_shapes() {
    let t = common::tiny();
    assert_eq!(t.ctx.inventory.entries().len(), 6);
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    assert_eq!(e.shape, vec![4, 6]);
    assert_eq!(e.dtype, safetensors::Dtype::BF16);
    assert!(e.editable);
}

#[test]
fn short_and_full_names_resolve_to_the_same_entry() {
    let t = common::tiny();
    let full = common::full("layers.0.mlp.down_proj");
    assert_eq!(t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().full_name, full);
    assert_eq!(t.ctx.inventory.resolve(&full).unwrap().full_name, full);
}

#[test]
fn vision_and_mtp_are_listed_but_not_editable() {
    let t = common::tiny();
    let fixed: Vec<_> = t.ctx.inventory.entries().iter().filter(|e| !e.editable).collect();
    assert_eq!(fixed.len(), 2);
    assert!(fixed.iter().all(|e| e.short_name.is_none()));
}

#[test]
fn values_read_back_as_written() {
    let t = common::tiny();
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    let mb = ModelBytes::open_base(&t.ctx).unwrap();
    let v = |k: u64| bf16::from_f32(0.01 * (k + 1) as f32).to_f32();
    assert_eq!(mb.get_f32(e, 0), v(0));
    assert_eq!(mb.get_f32(e, 7), v(7));                    // row 1, column 1
    assert_eq!(mb.column(e, 1), vec![v(1), v(7), v(13), v(19)]);
}

#[test]
fn bf16_rounding_is_nearest_even() {
    assert_eq!(bf16::from_f32(1.00390625).to_bits(), 0x3F80);
    assert_eq!(bf16::from_f32(1.01171875).to_bits(), 0x3F82);
}

#[test]
#[ignore] // needs models/base; run with: cargo test -p zerograd --test inventory -- --ignored
fn real_model_shapes() {
    let ctx = Context::open(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))).unwrap();
    let inv = &ctx.inventory;
    assert_eq!(inv.resolve("layers.15.mlp.down_proj").unwrap().shape, vec![1024, 3584]);
    assert_eq!(inv.resolve("embed_tokens").unwrap().shape, vec![248320, 1024]);
    assert!(inv.resolve("layers.23.mlp.down_proj").is_some());
    assert!(inv.resolve("layers.24.mlp.down_proj").is_none());
}
```

- [ ] **Step 3: Run them to make sure they fail.** Run `cargo test -p zerograd --test inventory`. Expected: compile errors.

- [ ] **Step 4: Implement** `model.rs`, `context.rs`, the fixture and the `inventory` subcommand. Use `half::bf16` for all BF16 conversions.

- [ ] **Step 5: Run the tests.** Run `cargo test -p zerograd --test inventory`, then the same with `-- --ignored`. Expected: all pass.

- [ ] **Commit** (you run git): `feat: tensor inventory and value access`

---

### Task 6: Edit format — parsing

**Files:**
- Create: `crates/zerograd/src/edit/mod.rs`, `crates/zerograd/src/edit/ast.rs`, `crates/zerograd/src/edit/grammar.pest`, `crates/zerograd/src/edit/parse.rs`
- Test: `crates/zerograd/tests/edit_parse.rs`

**Interfaces:**
- Consumes: `Fingerprint` (Task 1).
- Produces, with all types deriving `Debug, Clone, PartialEq`:
  - `pub struct EditFile { pub parent: ParentRef, pub author: Author, pub vectors: Vec<VectorDecl>, pub statements: Vec<Statement> }`
  - `pub enum ParentRef { Base, Release(String) }`. A release reference is `sha256:` followed by at least 12 hex characters.
  - `pub struct Author { pub model: String, pub effort: String }`
  - `pub struct VectorDecl { pub name: String, pub source: VectorSource, pub why: String, pub line: usize }`
  - `pub enum VectorSource { Typed(Vec<f32>), Measured { reference: String, fingerprint: Fingerprint } }`
  - `pub struct Statement { pub op: Op, pub why: String, pub line: usize }`
  - `pub enum Op`, with variants:
    - `Set { target: Target, value: Value }`
    - `Fill { target: Target, value: f32 }`
    - `Scale { target: Target, factor: f32 }`
    - `Remove { vector: String, tensor: String, columns: Vec<usize>, strength: f32 }`
    - `Add { vector: String, tensor: String, columns: Vec<usize>, strength: f32 }`
  - `pub enum Value { Scalar(f32), List(Vec<f32>) }`
  - `pub struct Target { pub tensor: String, pub index: Vec<IndexPart> }`
  - `pub enum IndexPart { At(usize), Range(usize, usize), All }`. A bare `:` means `All`.
  - `pub struct EditError { pub line: usize, pub message: String }`. Line 0 means the whole file.
  - `pub fn parse_edit(text: &str) -> Result<EditFile, Vec<EditError>>`. It strips a leading BOM, treats `\r\n` as `\n`, and returns every error it finds, sorted by line.
  - `edit/mod.rs` re-exports everything public from `ast` and `parse`, and later from `check` (Task 7) and `apply` (Task 8), so tests can `use zerograd::edit::*`.
- Syntax, as these tests use it:
  - The header is `parent: base` (or a release id), then `author: <model>, effort <effort>`.
  - Next come `vector <name> = typed [<numbers>]` or `vector <name> = measured "<run>/<name>" sha256:<hex>`, followed by the statements `set`, `fill`, `scale`, `remove … from … columns [...] strength s` and `add … to … columns [...] strength s`.
  - Each declaration and each statement is followed by `why: <non-empty text>`.
  - Blank lines and `#` comments are allowed, and lists may span lines.
  - A number is an optional sign, digits, an optional fraction and an optional exponent; there is no `inf` or `nan`.

- [ ] **Step 1: Write the failing tests**

```rust
use zerograd::edit::*;

const GOOD: &str = "\
parent: base
author: claude-opus-5-5, effort max

vector v = typed [1.0, 0.0, 0.0, 0.0]
why: unit vector along the first row

set layers.0.mlp.down_proj[0, 0] = 0.5
why: test set

remove v from layers.0.mlp.down_proj columns [1, 4] strength 1.0
why: test remove
";

#[test]
fn parses_header_vectors_and_statements() {
    let f = parse_edit(GOOD).unwrap();
    assert_eq!(f.parent, ParentRef::Base);
    assert_eq!(f.author, Author { model: "claude-opus-5-5".into(), effort: "max".into() });
    assert_eq!((f.vectors.len(), f.vectors[0].line), (1, 4));
    assert_eq!((f.statements.len(), f.statements[1].line), (2, 10));
    assert!(matches!(&f.statements[1].op,
        Op::Remove { vector, columns, strength, .. } if vector == "v" && *columns == vec![1, 4] && *strength == 1.0));
}

#[test]
fn statement_without_why_is_rejected() {
    let errs = parse_edit(&GOOD.replace("why: test set\n", "")).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].line, 7);
    assert!(errs[0].message.contains("why"));
}

#[test]
fn one_bad_line_rejects_the_file() {
    let errs = parse_edit(&GOOD.replace("[0, 0] = 0.5", "[0, 0] 0.5")).unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn crlf_and_bom_parse_like_lf() {
    let windows = format!("\u{feff}{}", GOOD.replace('\n', "\r\n"));
    assert_eq!(parse_edit(&windows).unwrap(), parse_edit(GOOD).unwrap());
}

#[test]
fn slices_are_zero_based_and_half_open() {
    let f = parse_edit(&GOOD.replace("set layers.0.mlp.down_proj[0, 0] = 0.5",
                                     "fill layers.0.mlp.down_proj[0:2, :] = 0.0")).unwrap();
    assert!(matches!(&f.statements[0].op,
        Op::Fill { target, .. } if target.index == vec![IndexPart::Range(0, 2), IndexPart::All]));
}

#[test]
fn non_finite_and_arithmetic_are_rejected() {
    for bad in ["= 1e39", "= inf", "= NaN", "= 1 + 2"] {
        assert!(parse_edit(&GOOD.replace("= 0.5", bad)).is_err(), "{bad} must be rejected");
    }
}

#[test]
fn measured_vectors_and_multiline_lists_parse() {
    let fp = format!("sha256:{}", "a".repeat(64));
    let f = parse_edit(&GOOD.replace("typed [1.0, 0.0, 0.0, 0.0]", &format!("measured \"r0001/loop\" {fp}"))).unwrap();
    assert!(matches!(&f.vectors[0].source,
        VectorSource::Measured { reference, fingerprint } if reference == "r0001/loop" && fingerprint.as_str() == fp));
    assert!(parse_edit(&GOOD.replace("[1.0, 0.0, 0.0, 0.0]", "[1.0,\n 0.0,\n 0.0, 0.0]")).is_ok());
}
```

- [ ] **Step 2: Run them to make sure they fail.** Run `cargo test -p zerograd --test edit_parse`. Expected: compile errors.

- [ ] **Step 3: Implement** the grammar in `grammar.pest` (`pest_derive`) and `parse_edit`, which walks the parse tree into the AST. Parse numbers as f32 and reject any result that isn't finite.

- [ ] **Step 4: Run the tests.** Run `cargo test -p zerograd --test edit_parse`. Expected: all pass.

- [ ] **Commit** (you run git): `feat: edit format parser`

---

### Task 7: Edit format — checking against the model

**Files:**
- Create: `crates/zerograd/src/edit/check.rs`, `crates/zerograd/src/measured.rs`
- Modify: `crates/zerograd/src/main.rs` (subcommand `check`)
- Test: `crates/zerograd/tests/edit_check.rs`

**Interfaces:**
- Consumes: `parse_edit`, the AST and `EditError` (Task 6); `Context` and `Inventory` (Task 5).
- Produces:
  - `#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)] #[serde(rename_all = "lowercase")] pub enum Label { Typed, Measured, External, Trained }`
  - `pub struct CheckedEdit { pub file: EditFile, pub text: String, pub edit_fingerprint: Fingerprint, pub parent_id: Fingerprint, pub label: Label, pub targeted_weights: u64, pub vectors: BTreeMap<String, Vec<f32>> }`
    - `edit_fingerprint` is taken over the file's bytes exactly as written.
    - `targeted_weights` counts the distinct (tensor, element) pairs any statement touches.
  - `pub fn check(path: &Path, ctx: &Context) -> Result<CheckedEdit, Vec<EditError>>`. It returns all errors, sorted by line. It checks:
    - the parent exists: `Base` gives `ctx.base.id`, a release gives its id through `load_release` (Task 9; until then a release parent is an error);
    - every tensor resolves and is editable;
    - the index count equals the tensor's rank, every index is in range, and every range is non-empty;
    - `set` with a number targets exactly one element, and `set` with a list matches the target's element count, read in row-major order with the last index fastest;
    - `remove` and `add` use 2-D tensors, with unique columns that are in range;
    - each vector is declared before use, its length equals the tensor's row count, and it isn't all zeros;
    - each measured vector's file exists and its fingerprint matches.
  - `pub fn measured_path(runs_dir: &Path, reference: &str) -> PathBuf`: `"<run>/<name>"` becomes `runs/<run>/vectors/<name>.safetensors`.
  - `pub fn save_measured(runs_dir: &Path, run: &str, name: &str, values: &[f32]) -> anyhow::Result<Fingerprint>`: one F32 tensor named `vector` with shape `[n]`. It refuses to overwrite.
  - `pub fn load_measured(runs_dir: &Path, reference: &str, expected: &Fingerprint) -> anyhow::Result<Vec<f32>>`: on a mismatch the error contains `fingerprint`.
  - CLI: `zerograd check <edit>` prints the parent, label, statement count and targeted weights; on failure it prints each error as `<file>:<line>: <message>`, then `N errors; nothing applied`.

- [ ] **Step 1: Write the failing tests**

```rust
mod common;
use zerograd::{edit::*, measured::*, model::VISION_PREFIX};

fn edit(body: &str) -> String { format!("parent: base\nauthor: test, effort none\n\n{body}") }

#[test]
fn typed_edit_is_labelled_typed_and_counts_targets() {
    let t = common::tiny();
    let p = common::write_edit(&t, "a", &edit("fill layers.0.mlp.down_proj[0:2, :] = 0.0\nwhy: x\n"));
    let c = check(&p, &t.ctx).unwrap();
    assert_eq!((c.label, c.targeted_weights), (Label::Typed, 12));
    assert_eq!(c.parent_id, t.ctx.base.id);
}

#[test]
fn measured_vector_makes_the_edit_measured() {
    let t = common::tiny();
    let fp = save_measured(&t.ctx.runs_dir(), "r0001", "v", &[0.0, 1.0, 0.0, 0.0]).unwrap();
    let p = common::write_edit(&t, "m", &edit(&format!(
        "vector v = measured \"r0001/v\" {fp}\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [2] strength 1.0\nwhy: y\n")));
    let c = check(&p, &t.ctx).unwrap();
    assert_eq!((c.label, c.targeted_weights), (Label::Measured, 4));
}

#[test]
fn bad_references_report_their_lines() {
    let t = common::tiny();
    let body = format!("\
set layers.0.mlp.down_projj[0, 0] = 1.0
why: unknown tensor

set layers.0.mlp.down_proj[4, 0] = 1.0
why: row 4 is out of range

set layers.0.mlp.down_proj[0:2, 0] = [1.0]
why: list too short

fill {VISION_PREFIX}blocks.0.attn.qkv.weight[0, 0] = 0.0
why: vision is not editable
");
    let errs = check(&common::write_edit(&t, "bad", &edit(&body)), &t.ctx).unwrap_err();
    assert_eq!(errs.iter().map(|e| e.line).collect::<Vec<_>>(), vec![4, 7, 10, 13]);
}

#[test]
fn vector_length_must_match_column_length() {
    let t = common::tiny();
    let body = "vector v = typed [1.0, 0.0, 0.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [0] strength 1.0\nwhy: y\n";
    let errs = check(&common::write_edit(&t, "len", &edit(body)), &t.ctx).unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn zero_vector_is_refused() {
    let t = common::tiny();
    let body = "vector v = typed [0.0, 0.0, 0.0, 0.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [0] strength 1.0\nwhy: y\n";
    let errs = check(&common::write_edit(&t, "zero", &edit(body)), &t.ctx).unwrap_err();
    assert!(errs[0].message.contains("zero"));
}

#[test]
fn duplicate_columns_are_refused() {
    let t = common::tiny();
    let body = "vector v = typed [1.0, 0.0, 0.0, 0.0]\nwhy: x\n\nadd v to layers.0.mlp.down_proj columns [3, 3] strength 1.0\nwhy: y\n";
    assert!(check(&common::write_edit(&t, "dup", &edit(body)), &t.ctx).is_err());
}

#[test]
fn changed_measured_vector_is_refused() {
    let t = common::tiny();
    let fp = save_measured(&t.ctx.runs_dir(), "r0001", "v", &[0.0, 1.0, 0.0, 0.0]).unwrap();
    std::fs::write(measured_path(&t.ctx.runs_dir(), "r0001/v"), b"tampered").unwrap();
    let body = format!("vector v = measured \"r0001/v\" {fp}\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [2] strength 1.0\nwhy: y\n");
    let errs = check(&common::write_edit(&t, "t", &edit(&body)), &t.ctx).unwrap_err();
    assert!(errs[0].message.contains("fingerprint"));
}

#[test]
fn save_measured_refuses_overwrite() {
    let t = common::tiny();
    save_measured(&t.ctx.runs_dir(), "r0001", "v", &[1.0]).unwrap();
    assert!(save_measured(&t.ctx.runs_dir(), "r0001", "v", &[2.0]).is_err());
}
```

- [ ] **Step 2: Run them to make sure they fail.** Run `cargo test -p zerograd --test edit_check`. Expected: compile errors.

- [ ] **Step 3: Implement** `measured.rs`, `check.rs` and the `check` subcommand.

- [ ] **Step 4: Run the tests.** Run `cargo test -p zerograd --test edit_check`. Expected: all pass.

- [ ] **Commit** (you run git): `feat: edit checking and measured vectors`

---

### Task 8: Computing patches

**Files:**
- Create: `crates/zerograd/src/patch.rs`, `crates/zerograd/src/edit/apply.rs`
- Test: `crates/zerograd/tests/patch.rs`

**Interfaces:**
- Consumes: `CheckedEdit` (Task 7); `ModelBytes` and `Inventory` (Task 5).
- Produces:
  - `#[derive(Debug, Clone, PartialEq)] pub struct TensorPatch { pub idx: Vec<u64>, pub old: Vec<u16>, pub new: Vec<u16> }`: BF16 bits, `idx` strictly ascending.
  - `#[derive(Debug, Clone, PartialEq)] pub struct Patch { pub tensors: BTreeMap<String, TensorPatch> }`, keyed by full tensor name, with:
    - `changed_weights(&self) -> u64`
    - `reversed(&self) -> Patch` (swaps `old` and `new`)
    - `save(&self, path: &Path) -> anyhow::Result<Fingerprint>`: a safetensors file with `<name>/idx` (U64), `<name>/old` and `<name>/new` (BF16), and no `__metadata__`, so the bytes are deterministic.
    - `load(path: &Path) -> anyhow::Result<Patch>`
  - `pub fn compute_patch(edit: &CheckedEdit, parent: &ModelBytes, inv: &Inventory) -> Result<Patch, Vec<EditError>>`, in `edit/apply.rs`, re-exported from `zerograd::edit`. Tensors with no changed elements are left out of the patch.

- [ ] **Step 1: Write the failing tests**

```rust
mod common;
use half::bf16;
use zerograd::{edit::*, model::ModelBytes, patch::*};

fn edit(body: &str) -> String { format!("parent: base\nauthor: test, effort none\n\n{body}") }
fn compute(t: &common::Tiny, text: &str) -> Result<Patch, Vec<EditError>> {
    let c = check(&common::write_edit(t, "e", &edit(text)), &t.ctx)?;
    compute_patch(&c, &ModelBytes::open_base(&t.ctx).unwrap(), &t.ctx.inventory)
}
fn v(k: u64) -> f32 { bf16::from_f32(0.01 * (k + 1) as f32).to_f32() }   // fixture values
fn b(x: f32) -> u16 { bf16::from_f32(x).to_bits() }

#[test]
fn set_fill_scale_touch_exact_elements() {
    let t = common::tiny();
    let p = compute(&t, "\
set layers.0.mlp.down_proj[0, 0] = 0.5
why: a

fill layers.0.mlp.down_proj[1, 0:3] = 0.0
why: b

scale layers.0.mlp.down_proj[2, :] by 2.0
why: c
").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!(tp.idx, vec![0, 6, 7, 8, 12, 13, 14, 15, 16, 17]);
    assert_eq!((tp.old[0], tp.new[0]), (b(v(0)), b(0.5)));
    assert_eq!(tp.new[1], b(0.0));
    assert_eq!(tp.new[4], b(2.0 * v(12)));
}

#[test]
fn remove_leaves_almost_nothing_along_v() {
    let t = common::tiny();
    let p = compute(&t, "vector v = typed [1.0, 2.0, 0.0, -1.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [1, 4] strength 1.0\nwhy: y\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    let n = (1.0f64 + 4.0 + 1.0).sqrt();
    let vh = [1.0 / n, 2.0 / n, 0.0, -1.0 / n];
    for col in [1u64, 4] {
        let w: Vec<f64> = (0..4).map(|r| {
            let k = r * 6 + col;
            // Unchanged weights (here row 2, where v̂ is 0) are not in the patch: use the parent's value.
            match tp.idx.iter().position(|&x| x == k) {
                Some(i) => bf16::from_bits(tp.new[i]).to_f32() as f64,
                None => v(k) as f64,
            }
        }).collect();
        let dot: f64 = w.iter().zip(vh).map(|(a, b)| a * b).sum();
        let norm = w.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(dot.abs() <= 0.01 * norm, "column {col}: {dot}");
    }
    assert!(tp.idx.iter().all(|k| k % 6 == 1 || k % 6 == 4));   // other columns untouched
}

#[test]
fn add_adds_the_scaled_unit_vector() {
    let t = common::tiny();
    let p = compute(&t, "vector v = typed [0.0, 3.0, 0.0, 4.0]\nwhy: x\n\nadd v to layers.0.mlp.down_proj columns [0] strength 0.5\nwhy: y\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!(tp.idx, vec![6, 18]);                             // rows 1 and 3 of column 0
    assert_eq!(tp.new, vec![b(v(6) + 0.3), b(v(18) + 0.4)]);
}

#[test]
fn same_weight_twice_keeps_the_parent_value_as_old() {
    let t = common::tiny();
    let p = compute(&t, "set layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: a\n\nset layers.0.mlp.down_proj[0, 0] = 0.25\nwhy: b\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!((tp.idx.clone(), tp.old[0], tp.new[0]), (vec![0], b(v(0)), b(0.25)));
    assert_eq!(p.reversed().reversed(), p);
}

#[test]
fn writing_the_parent_value_changes_nothing() {
    let t = common::tiny();
    let p = compute(&t, &format!("set layers.0.mlp.down_proj[0, 1] = {}\nwhy: same\n", v(1))).unwrap();
    assert_eq!(p.changed_weights(), 0);
}

#[test]
fn non_finite_results_are_refused() {
    let t = common::tiny();
    let errs = compute(&t, "fill layers.0.mlp.down_proj[0, 0] = 3.0e38\nwhy: a\n\nscale layers.0.mlp.down_proj[0, 0] by 10.0\nwhy: b\n").unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn patch_files_are_deterministic_and_round_trip() {
    let t = common::tiny();
    let p = compute(&t, "fill layers.0.mlp.down_proj[1, :] = 0.0\nwhy: a\n").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let f1 = p.save(&dir.path().join("a.safetensors")).unwrap();
    let f2 = p.save(&dir.path().join("b.safetensors")).unwrap();
    assert_eq!(f1, f2);
    assert_eq!(Patch::load(&dir.path().join("a.safetensors")).unwrap(), p);
}
```

- [ ] **Step 2: Run them to make sure they fail.** Run `cargo test -p zerograd --test patch`. Expected: compile errors.

- [ ] **Step 3: Implement `compute_patch` with exactly this arithmetic.** The tests check it, and Kaggle must reproduce it bit for bit.
  - Keep working values per tensor in a `BTreeMap<u64, f32>`. Each one starts from the parent's BF16 value, converted to f32 exactly.
  - `set` and `fill` assign the f32 value. `scale` does `w = w * s` in f32.
  - `remove` and `add` work in f64:
    - `n = sqrt(Σ v_i²)` and `v̂_i = v_i / n`;
    - for each listed column, in order: `dot = Σ_i v̂_i · w_i`, summed with `i` ascending;
    - `remove` sets `w_i = (w_i − s · dot · v̂_i) as f32`; `add` sets `w_i = (w_i + s · v̂_i) as f32`.
  - After each statement, a non-finite working value is an error at that statement's line.
  - At the end, `new = bf16::from_f32(w)` (round to nearest, ties to even). A non-finite BF16 value is an error at the last line that wrote it. An element is kept only if `new` differs from the parent's bits.

- [ ] **Step 4: Run the tests.** Run `cargo test -p zerograd --test patch`. Expected: all pass.

- [ ] **Commit** (you run git): `feat: patches from checked edits`

---

### Task 9: Releases — apply, build, verify

**Files:**
- Create: `crates/zerograd/src/release.rs`, `crates/zerograd/src/build.rs`
- Modify: `crates/zerograd/src/edit/check.rs` (release parents through `load_release`), `crates/zerograd/src/main.rs` (subcommands `apply`, `build`, `verify`, `release show`)
- Test: `crates/zerograd/tests/release.rs`

**Interfaces:**
- Consumes: `check`, `CheckedEdit`, `Label`, `Author` (Tasks 6–7); `compute_patch`, `Patch` (Task 8); `Context`, `ModelBytes` (Task 5).
- Produces:
  - `#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)] pub struct Release`, with fields:
    - `id`, `parent` and `patch`, all `Fingerprint`;
    - `edit: Option<Fingerprint>`, `label: Label`, `changed_weights: u64`;
    - `author: Option<Author>` and `source: Option<String>`;
    - `exposure: Vec<u64>` (empty until Plan 2);
    - `model_files: BTreeMap<String, Fingerprint>` and `created: String` (RFC 3339, UTC).
    - Add serde derives to `Author` if Task 6 didn't.
  - `pub fn release_id(parent: &Fingerprint, patch: &Fingerprint) -> Fingerprint` = `Fingerprint::of_bytes(format!("{parent}\n{patch}").as_bytes())`.
  - `pub fn save_release(ctx: &Context, r: &Release, patch: &Patch, edit_text: Option<&str>) -> anyhow::Result<()>` writes `releases/<id.short()>/` containing `release.json`, `patch.safetensors` and `edit.zg`. If that folder already holds the same id it does nothing; it never overwrites.
  - `pub fn load_release(ctx: &Context, id: &str) -> anyhow::Result<(Release, Patch)>`: accepts `sha256:<hex>` or a unique hex prefix of at least 12 characters, and checks the patch file's fingerprint against `r.patch`.
  - `pub fn chain(ctx: &Context, id: &Fingerprint) -> anyhow::Result<Vec<Patch>>`: the patches from the base to this release, oldest first.
  - `pub fn build_model(ctx: &Context, patches: &[Patch], out_dir: &Path) -> anyhow::Result<BTreeMap<String, Fingerprint>>`:
    - copies every base file into `out_dir`;
    - for each safetensors file, writes each patch's `new` bits at `data_start + 2 · idx`, after checking that the bytes there equal `old` (otherwise an error naming the tensor);
    - returns the fingerprints of the written safetensors files.
  - `pub fn apply_edit(ctx: &Context, edit_path: &Path) -> Result<Release, Vec<EditError>>` runs, in order:
    1. `check`;
    2. open the parent's bytes (the base, or the parent release built into `built_dir`);
    3. `compute_patch`;
    4. build into `built_dir/<short>`;
    5. `save_release`.

    If the release already exists, `apply_edit` returns the stored record unchanged, including its `created` time.
  - `pub fn build_release(ctx: &Context, id: &str, out: Option<&Path>) -> anyhow::Result<PathBuf>`
  - `pub fn verify_release(ctx: &Context, id: &str) -> anyhow::Result<()>`: rebuilds into a temporary folder and compares `model_files`. A bad patch file gives an error that mentions `patch`.
  - CLI:
    - `apply` prints the short id, label, changed weights and built folder;
    - `build <id> [--out <dir>]`;
    - `verify <id>` prints `ok` or the difference;
    - `release show <id>` prints the record.

- [ ] **Step 1: Write the failing tests**

```rust
mod common;
use zerograd::{edit::*, fingerprint::Fingerprint, release::*};

const SET2: &str = "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: a\n\nset layers.0.mlp.down_proj[0, 1] = 0.25\nwhy: b\n";

#[test]
fn empty_edit_gives_a_file_identical_to_the_base() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "empty", "parent: base\nauthor: test, effort none\n")).unwrap();
    assert_eq!(r.changed_weights, 0);
    assert_eq!(r.model_files["model.safetensors"], t.ctx.base.files["model.safetensors"]);
}

#[test]
fn apply_then_reverse_gives_the_base() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let (_, patch) = load_release(&t.ctx, r.id.short()).unwrap();
    let out = tempfile::tempdir().unwrap();
    let fps = build_model(&t.ctx, &[patch.clone(), patch.reversed()], out.path()).unwrap();
    assert_eq!(fps["model.safetensors"], t.ctx.base.files["model.safetensors"]);
}

#[test]
fn release_id_is_parent_plus_patch() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    assert_eq!(r.id, release_id(&t.ctx.base.id, &r.patch));
    assert_eq!(r.id, Fingerprint::of_bytes(format!("{}\n{}", t.ctx.base.id, r.patch).as_bytes()));
}

#[test]
fn applying_the_same_edit_twice_gives_the_same_release() {
    let t = common::tiny();
    let p = common::write_edit(&t, "a", SET2);
    let (r1, r2) = (apply_edit(&t.ctx, &p).unwrap(), apply_edit(&t.ctx, &p).unwrap());
    assert_eq!(r1, r2);
}

#[test]
fn release_records_label_author_and_count() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    assert_eq!((r.label, r.changed_weights), (Label::Typed, 2));
    assert_eq!(r.author.as_ref().unwrap().model, "test");
    assert_eq!(load_release(&t.ctx, r.id.short()).unwrap().0, r);
}

#[test]
fn edits_can_build_on_a_release() {
    let t = common::tiny();
    let a = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let b_text = format!("parent: {}\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 2] = 0.125\nwhy: c\n", a.id);
    let b = apply_edit(&t.ctx, &common::write_edit(&t, "b", &b_text)).unwrap();
    assert_eq!(b.parent, a.id);
    assert_eq!(chain(&t.ctx, &b.id).unwrap().len(), 2);
    verify_release(&t.ctx, b.id.short()).unwrap();
}

#[test]
fn verify_detects_a_tampered_patch() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let f = t.ctx.releases_dir().join(r.id.short()).join("patch.safetensors");
    let mut bytes = std::fs::read(&f).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&f, bytes).unwrap();
    assert!(verify_release(&t.ctx, r.id.short()).unwrap_err().to_string().contains("patch"));
}

#[test]
#[ignore] // needs models/base
fn real_model_empty_edit_is_identical() {
    let ctx = zerograd::context::Context::open(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))).unwrap();
    std::fs::create_dir_all(ctx.root.join("edits")).unwrap();
    let p = ctx.root.join("edits/empty.zg");
    std::fs::write(&p, "parent: base\nauthor: owner, effort none\n").unwrap();
    let r = apply_edit(&ctx, &p).unwrap();
    // The real Qwen3.5-0.8B shard has this name (revision 2fc06364715b967f1860aea9cf38778875588b17).
    let f = "model.safetensors-00001-of-00001.safetensors";
    assert_eq!(r.model_files[f], ctx.base.files[f]);
}
```

- [ ] **Step 2: Run them to make sure they fail.** Run `cargo test -p zerograd --test release`. Expected: compile errors.

- [ ] **Step 3: Implement** `release.rs`, `build.rs`, release parents in `check.rs`, and the subcommands. `build_model` copies each file (`std::fs::copy`), then opens the copy for writing and writes the patched elements. Contiguous indices can be written in one go. Also extend the `check` subcommand to print how many weights would change: it runs `compute_patch` without saving anything (spec 7.3: check "prints the label and how many weights change").

- [ ] **Step 4: Run the tests.** Run `cargo test -p zerograd`, then `cargo test -p zerograd --test release -- --ignored`. Expected: all pass. Note how long the real-model test takes and whether RAM stayed flat (memory mapping).
  - **Result (2026-12-18):** all pass. On the real model, the empty edit gives a byte-identical file in 2.0 s. An MIT-sized edit (131,072 targeted weights, 112,274 changed) runs `check` in 0.6 s and `apply` in 2.2 s with a 26 MB peak working set, and `verify` takes 2.2 s. RAM stays flat.

- [ ] **Commit** (you run git): `feat: releases, builds and verification`

---

### Task 10: Importing outside checkpoints

**Files:**
- Create: `crates/zerograd/src/import.rs`
- Modify: `crates/zerograd/src/main.rs` (subcommand `import`)
- Test: `crates/zerograd/tests/import.rs`

**Interfaces:**
- Consumes: `Inventory::from_dir`, `ModelBytes` (Task 5); `Patch` (Task 8); `Release`, `save_release`, `build_model`, `release_id` (Task 9).
- Produces:
  - `pub fn import_checkpoint(ctx: &Context, folder: &Path, label: Label, source: &str) -> anyhow::Result<Release>`:
    - `label` must be `External` or `Trained`;
    - every base tensor must appear exactly once across the folder's `*.safetensors` files, with the same shape and dtype; any other case is an error naming the tensor;
    - the patch is every element whose bits differ from the base;
    - `parent` = the base id, `author = None`, `edit = None`, and `source` is stored;
    - the model is built and recorded like an edit.
  - CLI: `zerograd import <folder> --label external|trained --source "<text>"`.

- [ ] **Step 1: Write the failing tests**

```rust
mod common;
use zerograd::{edit::Label, import::import_checkpoint};

#[test]
fn import_finds_changed_elements() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().clone();
    for k in [0u64, 5, 23] { common::poke_bf16(&ext.path().join("model.safetensors"), &e, k, -1.0); }
    let r = import_checkpoint(&t.ctx, ext.path(), Label::External, "test checkpoint").unwrap();
    assert_eq!((r.label, r.changed_weights), (Label::External, 3));
    assert_eq!(r.parent, t.ctx.base.id);
    assert_eq!(r.source.as_deref(), Some("test checkpoint"));
    assert_eq!(r.model_files["model.safetensors"],
               zerograd::fingerprint::Fingerprint::of_file(&ext.path().join("model.safetensors")).unwrap());
}

#[test]
fn import_reads_sharded_folders() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    let down = common::full("layers.0.mlp.down_proj");
    let mut tensors = common::fixture_tensors();
    tensors.iter_mut().find(|(n, _, _)| *n == down).unwrap().2[5] = -1.0;
    let (a, b) = tensors.split_at(3);
    common::write_safetensors(&ext.path().join("model-00001-of-00002.safetensors"), a);
    common::write_safetensors(&ext.path().join("model-00002-of-00002.safetensors"), b);
    let r = import_checkpoint(&t.ctx, ext.path(), Label::External, "sharded").unwrap();
    assert_eq!(r.changed_weights, 1);
}

#[test]
fn import_refuses_mismatched_or_missing_tensors() {
    let t = common::tiny();
    let down = common::full("layers.0.mlp.down_proj");
    let wrong = tempfile::tempdir().unwrap();
    let mut tensors = common::fixture_tensors();
    tensors.iter_mut().find(|(n, _, _)| *n == down).unwrap().1 = vec![6, 4];
    common::write_safetensors(&wrong.path().join("model.safetensors"), &tensors);
    let err = import_checkpoint(&t.ctx, wrong.path(), Label::External, "x").unwrap_err().to_string();
    assert!(err.contains("down_proj"));
    let missing = tempfile::tempdir().unwrap();
    let kept: Vec<_> = common::fixture_tensors().into_iter().filter(|(n, _, _)| *n != down).collect();
    common::write_safetensors(&missing.path().join("model.safetensors"), &kept);
    let err = import_checkpoint(&t.ctx, missing.path(), Label::External, "x").unwrap_err().to_string();
    assert!(err.contains("down_proj"));
}

#[test]
fn import_refuses_edit_labels() {
    let t = common::tiny();
    assert!(import_checkpoint(&t.ctx, &t.ctx.root.join("models/base"), Label::Typed, "x").is_err());
}
```

- [ ] **Step 2: Run them to make sure they fail.** Run `cargo test -p zerograd --test import`. Expected: compile errors.

- [ ] **Step 3: Implement** `import.rs` and the subcommand. Compare tensors one at a time through memory maps.

- [ ] **Step 4: Run the tests.** Run `cargo test -p zerograd`. Expected: all pass.
  - **Result (2026-12-19):** all pass, with 59 tests in the suite.
  - `apply` and `import` share `record_release`. Importing an edit's build gives the edit's own release id.
  - A changed F32 tensor is refused, because patches store BF16 only.
  - If an import is identical to an existing release, that release is returned with its own label. One model has one id.
  - Real model: a full 1.75 GB comparison takes 6 s with 8 MB of private RAM.

- [ ] **Commit** (you run git): `feat: import outside checkpoints`

---

### Task 11: Spike S4 — conversion round trip (and the laptop GGUF format)

**Files:**
- Create: `edits/s4-roundtrip.zg`, `tools/gguf/check_tensor.py`, `spikes/s4-convert/RESULT.md`

**Interfaces:**
- Consumes: `zerograd apply` (Task 9); the pinned llama.cpp version (Task 2); `dump_reference.py` (Task 3); `compare` (Task 4).
- Produces, in `RESULT.md`:
  - the exact conversion commands;
  - whether edited values survive conversion;
  - the chosen laptop format (BF16 or F32) and why;
  - the release id of `s4-roundtrip`, which Task 12 rebuilds on Kaggle.

- [ ] **Step 1: Set up Python on the laptop.**
  - Get llama.cpp's source at the pinned version into `third_party/llama.cpp/`.
  - Create `tools/.venv` and install `third_party/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`.
  - If you'd rather not install Python locally, do Steps 3–5 in a Kaggle CPU session and note that in `RESULT.md`.

- [ ] **Step 2: Write the test edit and apply it.**

```
parent: base
author: owner, effort none

fill layers.15.mlp.down_proj[:, 7] = 0.0
why: pipeline test: neuron 7 of layer 15 writes nothing

set layers.15.mlp.down_proj[3, 100] = 0.0625
why: pipeline test: a value exactly representable in BF16 and F16
```

Run `cargo run --release -p zerograd -- apply edits/s4-roundtrip.zg`. Expected: label `typed` and 1,025 changed weights, minus any element that was already that value. Keep the release id.

- [ ] **Step 3: Convert** the base and the edited folder (`models/built/<short>`) with `convert_hf_to_gguf.py` into `models/gguf/` as BF16 and F32. Also make an F16 version of the base, for Task 12.

- [ ] **Step 4: Check the tensor.** Write `tools/gguf/check_tensor.py <gguf> <tensor> [--diff <other.gguf>]` with the `gguf` package's `GGUFReader`. It prints the stored shape, the values in column 7 of rows 0–3, the value at row 3, column 100, and, with `--diff`, the count of differing elements. Element (r, c) is at flat index `r · 3584 + c` in both formats.
  - Run it on the edited BF16 file for `blk.15.ffn_down.weight`, diffing against the base BF16 file. Expected: zeros in column 7, `0.0625` at (3, 100), and a difference count equal to Step 2's count.

- [ ] **Step 5: Check the edited model against the official code.**
  - Run `dump_reference.py --model models/built/<short> --out reference/s4`.
  - Run `compare` on the edited BF16 GGUF against `reference/s4`. Expected: the same quality as the base in Task 4, showing the edit survived conversion.
  - Run `compare` with the base F32 GGUF against `reference/base` too. Pick the laptop format: F32 if it is clearly closer and fits in RAM, otherwise BF16.

- [ ] **Step 6: Write `RESULT.md`** with everything listed under Produces.

> **Result (2026-12-19):** Steps 1–4 and 6 are done. Release `16fe4690ef1b` has 1,025 changed weights, and both the BF16 and F32 GGUFs differ from the base in exactly those 1,025 elements. Step 5 was finished on 2026-12-20: the edited GGUFs match an edited reference (rebuilt on Kaggle from the patch, fingerprint-checked) as closely as the base matches its own. **Laptop format: F32.** See `spikes/s4-convert/RESULT.md`.

- [ ] **Commit** (you run git): `spike: S4 conversion round trip`

---

### Task 12: Spike S2 — Kaggle GPU check

**Files:**
- Create: `kaggle/build/` (a CPU notebook or script that builds the binaries), `kaggle/s2/` (a GPU notebook), `spikes/s2-kaggle/RESULT.md`

**Interfaces:**
- Consumes: the pinned llama.cpp version (Task 2); the `s4-roundtrip` release folder and the base F16 approach (Task 11); the capture binary and reference prompts (Tasks 2–4).
- Produces, in `RESULT.md`, for Plans 2–4:
  - build minutes, and how the source and binaries reach Kaggle;
  - tokens per second per T4 at 1, 8, 16 and 32 parallel answers, and at long answers;
  - VRAM used;
  - whether a stopped streamed request frees its slot;
  - whether CUDA capture works;
  - the result of the determinism check;
  - GPU hours used.

- [ ] **Step 1: Prepare the Kaggle account.**
  - Verify your phone number on Kaggle, so internet access and GPUs are available.
  - Install the Kaggle CLI on the laptop, with the API token in `%USERPROFILE%\.kaggle\kaggle.json`.
  - Upload the source as a private Kaggle dataset, leaving out `models/`, `target/` and `reference/`. Any other way to get the source there is fine; record which one you use.

- [ ] **Step 2: Build in a CPU-only session**, so no GPU hours are spent compiling.
  - Install Rust with rustup (minimal profile) and build `zerograd --release`.
  - Build llama.cpp at the pinned version with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, targets `llama-server` and `llama-batched-bench`.
  - Build the S1 spike with `llama-cpp-4`'s CUDA feature (CUDA arch 75).
  - Save the binaries as a dataset named `zerograd-bin`. Expected: everything builds. Record the minutes.

- [ ] **Step 3: Check determinism in a GPU session** (T4 × 2, internet on, `zerograd-bin` and the `s4-roundtrip` release folder attached).
  - Download the base model at the revision from Task 1, copy the attached release folder into `releases/`, and run `zerograd base init models/base`, then `zerograd build <s4 id>`.
  - Expected: the same base id and the same built `model.safetensors-00001-of-00001.safetensors` fingerprint as on the laptop (spec 7.3: "the same edit on the laptop and on Kaggle gives the same release id and file fingerprint").

- [ ] **Step 4: Measure speed.**
  - Convert the base to F16 GGUF.
  - With `CUDA_VISIBLE_DEVICES=0`, run `llama-batched-bench` with `-npp 512 -ntg 4096 -npl 1,8,16,32` and a `-c` large enough for the largest batch. Then run once more with `-npp 512 -ntg 32768 -npl 8`, or the largest npl that fits.
  - Record the token-generation tokens/s for each, and VRAM from `nvidia-smi`.

- [ ] **Step 5: Check that stopping works.**
  - Start `llama-server --jinja -np 8` on GPU 0.
  - Send one streaming chat request with `curl`: thinking on (`"chat_template_kwargs": {"enable_thinking": true}`), temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, `max_tokens` 32768.
  - Kill `curl` after 20 seconds, then query `GET /slots`. Expected: the slot is idle again within a few seconds.

- [ ] **Step 6: Check CUDA capture.** Run the CUDA build of the S1 spike on one reference prompt. Expected: layer 15's values match the CPU capture within Task 4's measured differences.

- [ ] **Step 7: Write `RESULT.md`** with everything listed under Produces, including the GPU hours used, read from Kaggle's quota page.

> **Result (2026-12-21):** done, 0.10 GPU hours. Kaggle and the laptop give identical release ids, model files and GGUFs. One T4 generates about 800 tok/s at 32 parallel answers (F16), and about 330 tok/s at 16 parallel near 32k tokens. A cut request frees its slot in 0.11 s. CUDA capture works; F32 stays inside the proposed tolerances, F16 is about 14 times noisier. Jobs live in `kaggle/`, sent with `kaggle/job.py`. See `spikes/s2-kaggle/RESULT.md`.

- [ ] **Commit** (you run git): `spike: S2 Kaggle GPU check`

---

## After this plan

Plans 2–4 are written once the four `RESULT.md` files exist, because they depend on those results:

- **Plan 2** (M2): running the model from zerograd, recording internal values with frozen tensor names, the reference-check command with frozen tolerances, the exposure log and author mode, the practice-run limit, the permission profile, and the Kaggle job commands.
- **Plan 3** (M3): the analysis commands and `brief`.
- **Plan 4** (M4): data and sealing, the loop detector and early-stop check, the benchmark runner, scoring and statistics, then the original model's full test.
