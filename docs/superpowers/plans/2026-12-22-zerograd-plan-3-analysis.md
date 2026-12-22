# zerograd Plan 3: analysis commands and `brief` — Implementation Plan

> **For agentic workers:** Claude implements this plan task by task in the main session (no subagents, to save usage), runs the tests, and afterwards explains every file to the owner in plain words. Use superpowers:executing-plans. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the weight author can find out, with short logged commands, where in the model a behaviour lives and which weights write it.

**Architecture:** new commands on top of what exists: they read finished recordings, answer files and weight files, and do plain arithmetic. None of them runs the model, so they need no engine, cost no practice runs, and work in the ordinary build. Each command is a library function returning a struct, plus a printer in `cli.rs`.

**Tech Stack:** as Plan 2. No new crates: everything here is dot products, averages and resampling, so a linear-algebra library isn't needed.

**Spec:** [docs/superpowers/specs/2026-11-29-zerograd-design.md](../specs/2026-11-29-zerograd-design.md). This plan covers milestone M3: section 7.6 and the `brief` part of 7.11.

## Claude usage

One task at a time; check `/usage` before each. Nothing here is heavy, needs max effort or uses GPU hours.

| Task | Size |
|---|---|
| 1. Recordings that can be read back and split in half | small |
| 2. `mean-diff` and `similar` | moderate |
| 3. `inspect`, `align` and `contrib` | moderate |
| 4. `lens` | moderate |
| 5. `compare` and `brief` | moderate |
| 6. A known-answer check, and the author's instructions | small |

## Global Constraints

- All global constraints of Plans 1 and 2 still hold.
- "A fixed set of logged commands, each printing a short table (aim: under about 60 lines)." Here: at most 60 lines, tested.
- "No gradients, training or automated search for edits." These commands measure and rank. None proposes strengths, tries edits or optimises anything.
- Measured vectors are never overwritten, and are saved unscaled, as F32.
- Sums and dot products are done in f64. The same inputs give the same output on every machine, so nothing prints times or random values without a fixed seed.
- **Checks in this plan never use looping text.** Claude also writes this code, and a result about loops seen here would be outside the exposure log. Real-model checks use a different contrast, English against French.
- Any recording or answers file is checked against the fingerprint in its `run.json` before use. Unfinished runs are refused.
- The Kaggle programs are not rebuilt in this plan. Plan 4 changes the code again; one rebuild after that is enough (about 50 minutes, no GPU quota).

**Changes from the spec, for the owner to approve with this plan:**
1. Recordings also store the totals of half of the texts. The spec wants `mean-diff` to say how consistent a direction is across answers, and today's recordings can't tell.
2. `mean-diff` and `contrib` accept several layers (`--layer 0-23`) and then print one line per layer. Otherwise a first look would take 24 commands.
3. A vector can also be one column or row of a weight matrix, so the author can ask what a single neuron writes.
4. `compare` has no practice accuracy yet; that needs Plan 4's scoring.

**Left for Plan 4, found while planning:** the author has no way yet to turn a run's answers into a labelled texts file for `record`, or to read a practice answer. Both need the loop detector and the practice/sealed split, so they belong there. Authoring can't start before then.

## Review Focus

1. **Labels that alternate in the texts file** (A, B, A, B…): splitting by line number would put all of A in one half. The halves must be counted per label. Test: Task 1, `halves_are_split_within_each_label`.
2. **A label with only one text**, or a recording made before this plan: consistency shows as `-`, not as a number or a crash. Test: Task 2, `one_text_gives_no_consistency`.
3. **A recording of an edited model:** `contrib` must use that model's weights, not the original's. Test: Task 3, `contrib_uses_the_recorded_model`.
4. **Comparing runs with different questions or settings** must be refused, saying what differs. Test: Task 5, `compare_refuses_different_settings`.
5. **`brief` with nothing there yet**, or with an interrupted run or damaged record: it still prints the rest. Test: Task 5, `brief_survives_empty_and_broken_projects`.

## Files

All in `crates/zerograd/src/`:

| File | Responsibility |
|---|---|
| `record.rs` (changed) | also totals of half the texts; reading a recording back |
| `vector.rs` | names of vectors, loading them, dot product and cosine |
| `analysis/mod.rs` | the module list and `Table`, a small text-table printer |
| `analysis/mean_diff.rs` | difference between two labels, saved as a measured vector |
| `analysis/weights.rs` | `inspect`, `align`, `contrib` |
| `analysis/lens.rs` | which tokens a vector pushes up or down |
| `analysis/compare.rs` | two runs side by side, with intervals |
| `analysis/brief.rs` | the state at the start of a session |
| `stats.rs` | the fixed random generator (moved from `record.rs`) and the bootstrap |

---

### Task 1: Recordings that can be read back and split in half

**Files:**
- Create: `src/stats.rs`
- Modify: `src/record.rs`, `src/lib.rs`
- Test: `tests/record.rs`

**Interfaces:**
- Produces:
  - `pub struct SplitMix(u64)` with `new(seed: u64)` and `below(&mut self, n: u64) -> u64`: the code now inside `Recorder`, giving the same numbers.
  - Extra tensors in `record.safetensors`; everything there today stays as it is:
    - `<label>/<point>/<layer>/half_sum`: F64 `[width]`, the sum over the first half
    - `<label>/half_count`: U64 `[1]`, positions in the first half
    - `<label>/texts`: U64 `[1]`, texts in which the label occurs
  - `pub struct Recording`, with `open(ctx: &Context, run: &str) -> anyhow::Result<Recording>`, `run(&self) -> &RunRecord`, `labels(&self) -> Vec<String>`, `layers(&self, point: Point) -> Vec<u32>`, `count(&self, label: &str) -> anyhow::Result<u64>`, `texts(&self, label: &str) -> Option<u64>`, `stats(&self, label: &str, point: Point, layer: u32) -> anyhow::Result<Stats>`. The existing engine-only struct `Recording` is renamed `Recorded`.
  - `pub struct Stats { pub count: u64, pub mean: Vec<f64>, pub var: Vec<f64>, pub halves: Option<[Vec<f64>; 2]> }`. `halves` holds the two half means; `None` if a half is empty or the tensors are missing.

Decisions:
- "First half" means the 1st, 3rd, 5th… text **in which that label occurs**, counted per label.
- The second half is total minus first half.
- `open` refuses a run that isn't a `record` run or isn't finished, and a file whose fingerprint doesn't match `run.json`. An unknown label or layer is an error listing the ones that exist.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `halves_are_split_within_each_label` | texts labelled A, B, A, B, one position each, rows filled with 1, 10, 3, 30: A's halves are 1 and 3, B's are 10 and 30; `texts` is 2 for both |
| `a_label_from_spans_counts_its_own_texts` | texts 1 and 2 have a span `x`, text 3 doesn't: `texts("x") == 2`, with one text in each half |
| `saved_recording_reads_back` | mean and variance of rows 1 and 3 are 2 and 1; `labels` and `layers` are right |
| `old_recording_has_no_halves` | a file without the three new tensors opens; `halves` and `texts` are `None` |
| `changed_or_unfinished_recording_is_refused` | one byte changed: `Err` naming the file; `finished: None`: `Err` containing `not finished` |

- [x] **Step 2:** Run `cargo test --test record`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Expected: all pass, the old sampling tests unchanged.
> **Result (2026-12-22):** done. 118 ordinary tests (5 new) and the 5 real-model tests pass. No recording made by the new code from the command line yet; that comes with Task 6.

- [ ] **Commit** (owner): `store half totals in recordings so a direction's consistency can be checked`

---

### Task 2: `mean-diff` and `similar`

**Files:**
- Create: `src/vector.rs`, `src/analysis/mod.rs`, `src/analysis/mean_diff.rs`
- Modify: `src/measured.rs`, `src/cli.rs`, `src/lib.rs`
- Test: `tests/analysis.rs`

**Interfaces:**
- Consumes: `Recording`, `Stats`, `save_measured`, `load_measured`.
- Produces:
  - `pub enum VectorRef { Measured(String), Column { tensor: String, index: usize }, Row { tensor: String, index: usize } }` with `parse(s: &str) -> anyhow::Result<VectorRef>`. Forms: `<run>/<name>`, `<tensor>/col/<j>`, `<tensor>/row/<i>`. Square brackets aren't used because the author's `guard.py` blocks them.
  - `VectorRef::load(&self, ctx: &Context, model: &ModelBytes) -> anyhow::Result<Vec<f32>>`
  - `vector::dot(a: &[f32], b: &[f32]) -> f64`, `vector::norm(a: &[f32]) -> f64`, `vector::cosine(a: &[f32], b: &[f32]) -> anyhow::Result<f64>` (`Err` on different lengths or a zero vector)
  - `measured::save_or_same(runs_dir: &Path, run: &str, name: &str, values: &[f32]) -> anyhow::Result<Fingerprint>`: returns the fingerprint if the file already holds exactly these numbers, and refuses if it holds others.
  - `mean_diff::mean_diff(r: &Recording, a: &str, b: &str, point: Point, layer: u32) -> anyhow::Result<MeanDiff>` with `pub struct MeanDiff { pub vector: Vec<f32>, pub size: f64, pub vs_spread: f64, pub halves: Option<f64> }`
  - `Table::new(headers: &[&str])`, `row(&mut self, cells: Vec<String>)`, `print(&self, out: &mut Vec<u8>) -> std::io::Result<()>`
  - CLI: `mean-diff <run> <A> <B> --at <residual|mlp_out|neurons> --layer <L or range>`; `similar <v1> <v2> [--model <id>]`

Decisions:
- The vector is `mean(A) − mean(B)`, averaged over positions, so long texts count more. The output says how many positions and texts each label has.
- `size` is the vector's length. `vs_spread` is `size / sqrt(Σ_d (var_A[d] + var_B[d]) / 2)`: how big the difference is next to the normal variation.
- `halves` is the cosine between `A₁ − B₁` and `A₂ − B₂`. Near 1 means both halves of the texts give the same direction.
- One layer: the vector is saved as `<A>_minus_<B>.<point>.L<layer>`, and the last line can be pasted into an edit file: `vector <name> = measured "<run>/<file>" sha256:<64 hex>`. The suggested name uses only characters the edit grammar allows. Several layers: the table only, nothing saved.
- `--model` is a release id or `base` (the default), and only matters for columns and rows.
- `similar` also prints what chance looks like for that length: `1/sqrt(n)`, about 0.031 for 1,024 numbers.

- [x] **Step 1: Write the failing tests** (a helper writes a small finished recording into `tiny()`):

| Test | Asserts |
|---|---|
| `mean_diff_is_a_minus_b` | A's rows are 3 and 5, B's 1 and 1 in every dimension: the vector is 3 everywhere and `size` is `3·sqrt(1024)` = 96 within 1e-9; `vs_spread` is `3/sqrt(0.5)` within 1e-9 |
| `halves_agree_or_disagree` | equal half differences give 1 within 1e-9; opposite ones give −1 |
| `one_text_gives_no_consistency` | `halves == None`, and the command prints `-` |
| `printed_vector_line_works_in_an_edit` | the last line plus a `why:` in an edit file passes `parse_edit`, and the reference loads with that fingerprint |
| `running_mean_diff_twice_is_fine` | same fingerprint; with other numbers under the same name: `Err` |
| `a_range_of_layers_saves_nothing` | one row per layer, and no `vectors/` folder |
| `vector_names_parse` | the three forms parse; `a/b/c`, `x/col/-1` and `../a/b` are `Err` |
| `similar_checks_lengths` | 1 for a vector with itself; lengths 1,024 and 3,584: `Err` naming both |

- [x] **Step 2:** Run `cargo test --test analysis`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Expected: all pass.
> **Result (2026-12-22):** done. 127 tests pass (9 new). Also added: a difference of zero is not saved, and comparing a label with itself is refused. `similar` was tried on the real model; `mean-diff` so far only on hand-made recordings (Task 6 uses a real one).

- [ ] **Commit** (owner): `measure the difference between two kinds of text as a reusable vector`

---

### Task 3: `inspect`, `align` and `contrib`

**Files:**
- Create: `src/analysis/weights.rs`
- Modify: `src/cli.rs`
- Test: `tests/analysis.rs`, `tests/engine_real.rs`

**Interfaces:**
- Consumes: `VectorRef`, `Recording`, `Table`, `release::{full_id, open_parent}`.
- Produces:
  - `inspect <tensor> [--model <id>] [--rows a:b] [--cols c:d]`: shape, type, role, smallest, largest, mean, spread, and the smallest, middle and largest column length. With `--rows`/`--cols` it prints the values themselves, at most 64.
  - `align <v> <tensor> [--rows] [--top N] [--model <id>]`: the columns (or rows) most aligned with `v`, by |cosine|, with cosine and length. Default 20, at most 40.
  - `contrib <run> <v> <A> <B> --layer <L or range> [--top N]`
  - `weights::align(m: &ModelBytes, e: &TensorEntry, v: &[f32], rows: bool) -> anyhow::Result<Vec<(usize, f64, f64)>>` (index, cosine, length; sorted)
  - `weights::contributions(mean_a: &[f64], mean_b: &[f64], along: &[f64]) -> Vec<(usize, f64, f64)>` (neuron, A, B; sorted by |A − B|). `along[j]` is column *j* · v̂.

Decisions:
- `contrib` for one layer: a neuron's contribution under a label is its average activation times (its `down_proj` column · v̂). The table shows the top 20 neurons with A, B and A − B. Two more lines give the indices of the top N neurons (default 64, at most 256) and the share of the whole layer's A − B they add up to.
- `contrib` for several layers: per layer, the A − B contribution along v̂ of the MLP and of the block before it (`mixer`: attention or DeltaNet). `mixer = residual(L) − residual(L−1) − mlp_out(L)`, so it needs `residual` and `mlp_out` recorded at those layers, and shows `-` where they aren't (always at layer 0).
- Weights always come from the model that was recorded (`run.release`). There is no `--model` here.
- **Built-in check:** the sum over all neurons must equal the recorded `mlp_out` mean · v̂ within 0.1 % of `‖mean mlp_out‖`. If `mlp_out` was recorded and this fails, the command is an error.
- Ties are sorted by index.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `align_finds_the_matching_column` | `v` = column 3 of the fixture's `down_proj`: index 3 is first, cosine 1 within 1e-6; `-v` gives −1, also first |
| `align_refuses_a_wrong_length` | `Err` containing both lengths and `--rows` |
| `contributions_are_activation_times_column` | means A `[2, 1]`, B `[0, 1]`, along `[0.5, −3]`: `[(0, 1, 0), (1, −3, −3)]` |
| `contrib_uses_the_recorded_model` | a recording of a release that zeroes column 0: neuron 0's contribution is 0 |
| `inspect_prints_exact_values` | `--rows 0:2 --cols 0:3` prints the fixture's six numbers; 65 values: `Err` |
| `tables_stay_under_60_lines` | the longest allowed output of each command |

  In `tests/engine_real.rs`: `neuron_contributions_add_up`: record two short texts at layers 14 and 15 (all points), then at layer 15 the neuron sum matches `mlp_out` · v̂ within the 0.1 % rule, for v̂ = the difference between the two texts.

- [x] **Step 2:** Run `cargo test --test analysis`. Expected: the new tests fail.
- [x] **Step 3:** Implement. If `Recorder`'s fixed row width of 1,024 gets in the way of the four-number fixture, test the arithmetic through `contributions` and use a wider fixture tensor for `contrib_uses_the_recorded_model`.
- [x] **Step 4:** Run `cargo test`, then `build-engine.cmd test`. Expected: all pass.
> **Result (2026-12-22):** done. 134 ordinary tests (7 new) and 6 real-model tests (1 new) pass. On the real model the neuron sums match the MLP's output within 1.7e-8. `align` over one MLP matrix takes 0.05 s, and over the 254-million-weight embedding 0.8 s. Differences from the plan:
> - `ModelBytes::for_rows` reads whole tensors row by row; `lens` will use it too.
> - `inspect` prints at most 40 rows as well as at most 64 values, to stay under 60 lines.
> - `contrib` over several layers also shows the total in the residual stream.

- [ ] **Commit** (owner): `show which layers and neurons write along a direction`

---

### Task 4: `lens`

**Files:**
- Create: `src/analysis/lens.rs`
- Modify: `src/cli.rs`
- Test: `tests/analysis.rs`, `tests/engine_real.rs`

**Interfaces:**
- Consumes: `VectorRef`, `ModelBytes`.
- Produces:
  - `lens::scores(m: &ModelBytes, inv: &Inventory, v: &[f32]) -> anyhow::Result<Vec<f32>>`: one score per row of `embed_tokens`, `E[t] · ((1 + w) ∘ v̂)`, where `w` is the final `norm`.
  - `lens::final_logits(m: &ModelBytes, inv: &Inventory, h: &[f32], eps: f64) -> anyhow::Result<Vec<f32>>`: the same for a full residual row, with the norm's division by `sqrt(mean(h²) + eps)`. Used only to prove the formula. `eps` is `rms_norm_eps` in the base's `config.json`.
  - `pub struct Vocab` with `load(base_dir: &Path) -> anyhow::Result<Vocab>` and `text(&self, id: u32) -> Option<String>`
  - CLI: `lens <v> [--top N] [--model <id>]`: the tokens pushed up most and down most, side by side. Default 20, at most 50.

Decisions:
- Scores are shown as standard deviations from the average token: adding the same amount to every token changes nothing in the model's choice, and the real scale depends on the text.
- Token texts come from `vocab.json` (byte-level encoding, undone with the standard GPT-2 byte table) and `added_tokens` in `tokenizer.json`. Rows without a token (the matrix has 248,320 rows, the vocabulary fewer) are left out.
- Token text is printed quoted, with spaces, line breaks and incomplete characters made visible, so it can't break the table.
- The help text says that for early and middle layers this is only a hint: later layers still change the result.
- The matrix is read row by row from the memory map, never copied whole.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `lens_multiplies_by_norm_and_embedding` | a fixture with a final `norm`: scores equal a hand-computed list within 1e-6 |
| `tokens_decode` | a vocabulary with `Ġcat`, `Ċ` and `Ã©` gives ` cat`, a line break and `é`; an id beyond the vocabulary gives `None` |

  In `tests/engine_real.rs`: `lens_formula_gives_the_real_logits`: for one short prompt, `final_logits` of the residual at layer 23, last position, matches the engine's logits within 0.02 at every token. The final norm's numbers are much larger than the other norms' (mean 3.3), so `1 + w` must be proven here, not assumed.

- [x] **Step 2:** Run `cargo test --test analysis`. Expected: the new tests fail.
- [x] **Step 3:** Implement. If the real test fails, try `w` in place of `1 + w`. Whichever passes stays, and the role text in `model.rs` is corrected if needed.
- [x] **Step 4:** Run `cargo test`, then `build-engine.cmd test`. Expected: all pass. Time `lens layers.15.mlp.down_proj/col/7` on the real model; aim: under 10 seconds.
> **Result (2026-12-22):** done. 137 ordinary tests (3 new) and 7 real-model tests (1 new) pass. `final_logits` matches the engine within 0.000005 on all 248,320 rows, which proves that the final norm is `1 + w`. For one neuron, the top 12 words both ways and their scores are the same as in an independent Python calculation with the official tokenizer. It takes 1.4 s. Random directions reach scores of about 5, so the output says so.

- [ ] **Commit** (owner): `show which words a direction makes more or less likely`

---

### Task 5: `compare` and `brief`

**Files:**
- Create: `src/analysis/compare.rs`, `src/analysis/brief.rs`
- Modify: `src/stats.rs`, `src/cli.rs`
- Test: `tests/analysis.rs`

**Interfaces:**
- Consumes: `run::load`, `Stop`, `Log`, `SplitMix`.
- Produces:
  - `pub struct AnswerInfo { pub id: String, pub sample: u32, pub stop: Stop, pub tokens: usize }` and `compare::answer_infos(ctx: &Context, run: &str) -> anyhow::Result<Vec<AnswerInfo>>`: reads `answers.jsonl` line by line and keeps no texts.
  - `stats::bootstrap(n: usize, seed: u64, f: &mut dyn FnMut(&[usize]) -> f64) -> (f64, f64)`: 10,000 resamples of `0..n` with replacement; returns the 2.5 % and 97.5 % points.
  - `compare <run A> <run B>`: loop rate of each and the difference B − A, with 95 % intervals; average length of the finished answers and how many there are.
  - `brief`: the state at the start of a session.

Decisions:
- Loop rate = (`limit` + `cut`) / answers, first averaged within a problem, then over problems. The bootstrap resamples problems, with the same ones for A and B.
- Refused unless both runs are finished `generate` runs with the same problems file, format and settings. The error names what differs. Only the model may differ.
- A note is printed if every answer in a run ended the same way: the interval is then a single point and says little.
- `brief` prints, newest first and at most 8 of each, with a line saying how many are left out:
  1. practice runs used and left
  2. runs: id, model, kind; for `generate`, answers and loop rate; `not finished` where that holds
  3. measured vectors, with full fingerprints
  4. releases: id, parent, label, changed weights, author
- `brief` never shows answers or problems, and costs no practice run. A damaged `run.json` or release is one line with its error; the rest is still printed.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `bootstrap_is_repeatable_and_sensible` | the same seed gives the same interval; for the mean of 50 zeros and 50 ones, the interval contains 0.5 and is 0.17 to 0.22 wide |
| `loop_rate_averages_within_problems` | problem 1: limit, finished; problem 2: cut, limit: rate 0.75 |
| `compare_is_paired` | B equals A except that one of four looping problems finishes: difference −0.25; comparing A with itself: 0, interval [0, 0] |
| `compare_refuses_different_settings` | another `max_tokens`: `Err` containing `max_tokens`; another problems file: `Err` containing `problems` |
| `brief_survives_empty_and_broken_projects` | an empty project: exit 0; one good and one damaged run: both are listed, the damaged one with an error |
| `brief_is_short_and_shows_no_answers` | 100 runs, 100 vectors and 100 releases: at most 60 lines; an answer containing `canary` doesn't appear |

- [x] **Step 2:** Run `cargo test --test analysis`. Expected: the new tests fail.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Expected: all pass.
> **Result (2026-12-22):** done. 144 tests pass (7 new). Tried on two made-up runs of 512 answers with up to 32,768 tokens (350 MB): both commands take under a second. Differences from the plan:
> - A run stopped by `--max-minutes` counts as finished but lacks answers, mostly the long, looping ones, so its loop rate would look too low. Runs now record how many questions they had (`questions` in the settings). `compare` refuses incomplete runs, and `brief` shows how many answers are missing instead of a loop rate.
> - `compare::read_answers` returns the answers together with the run and the number missing, in place of `answer_infos`.

- [ ] **Commit** (owner): `compare two models' answers with intervals and summarise the project for each session`

---

### Task 6: A known-answer check, and the author's instructions

The commands are tried on a question whose answer is known: French text against English text. If they work, the direction they find should push French words up.

**Files:**
- Create: `docs/results/m3-analysis-check.md`, `tools/reference/languages.jsonl` (20 short everyday English texts and the same 20 in French, labels `english` and `french`, alternating)
- Modify: `author/start.py` (`RULES`), `author/README.md`, `author/test_guard.py`

- [x] **Step 1: Write the pass rules** into `m3-analysis-check.md` before running anything:
  1. `mean-diff` French minus English, `residual`, layer 23: the two halves agree with cosine above 0.5.
  2. `lens` of that vector: at least 10 of the top 20 tokens are French words or word pieces, and at most 2 of the bottom 20 are. Tokens that fit both languages count for neither.
  3. The sum check inside `contrib` passes at every layer.
  4. The largest rise along that vector in `contrib --layer 0-23` is reported as it is, with no pass rule.
- [x] **Step 2: Run it** in a scratch copy with hard links to the model (`target/check/`; zerograd works on the folder it is started from), so that `brief` in the real project stays clean: `record` all layers and points (a few minutes on the laptop), then every command of this plan once. If a rule fails, find out why before changing anything, and report the first result too.
- [x] **Step 3:** Add to `RULES` in `author/start.py`: start with `zerograd brief`; keep notes for the next session in `edits/notes.md`, because nothing else is remembered. Describe both in `author/README.md`.
- [x] **Step 4:** Add the new commands with typical arguments to `test_guard.py` (they must pass the guard), then run `python author/test_guard.py`. Expected: OK.
- [x] **Step 5:** Write down the results, the time each command took and its number of lines, and delete `target/check/`.
> **Result (2026-12-22):** done, all rules passed (`docs/results/m3-analysis-check.md`). It also exposed a wrong setting name in `brief` and two misleading messages, now fixed. 144 tests and the guard tests pass. The owner should repeat the lock test before the first authoring session, because `author/start.py` changed (only its instructions).

- [ ] **Commit** (owner): `check the analysis commands on a question with a known answer`

## After this plan

Plan 4: practice and sealed data, the loop detector and early-stop check, labelled texts from answers, reading practice answers, scoring and statistics, the Kaggle rebuild, and the original model's full test. Only then does the author write weights.
