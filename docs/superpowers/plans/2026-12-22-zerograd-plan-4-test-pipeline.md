# zerograd Plan 4: questions, loop detector, scoring and the original model's full test — Implementation Plan

> **For agentic workers:** Claude implements this plan task by task in the main session (no subagents, to save usage), runs the tests, and afterwards explains every file to the owner in plain words. Use superpowers:executing-plans. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a test we can trust, shown by reproducing MIT's published scores for the original model, and everything the weight author needs to start.

**Architecture:** Python scripts prepare the questions and call the standard answer checkers. Everything else is in zerograd. The loop detector is a `Watch` for `generate`, and the same code labels loops in finished answers. Generation runs on Kaggle, scoring on the laptop.

**Tech Stack:** as Plan 3, plus, in Python only: `pyarrow` (reading the published datasets), `math-verify` 0.9.0, and Google's IFEval checker at commit `e6890f85757dd84e27ca6df2dd30651dafad28e0`. No new Rust crates.

**Spec:** [docs/superpowers/specs/2026-11-29-zerograd-design.md](../specs/2026-11-29-zerograd-design.md). This plan covers milestone M4: sections 7.7, 7.8, the data part of 7.10, and steps 2 and 3 of 8.2. Authoring (M5) and the final tests (M6) come after it.

## Cost

Check `/usage` before each task. **The GPU hours are estimates.** We have measured F16 speed at full length but not F32, and how early loops start is unknown. Quota: 30 h per week, 29.8 h left on 2026-12-22, renewed on 2026-12-26.

| Task | Claude usage | Kaggle GPU |
|---|---|---|
| 1. Practice and sealed questions | small | – |
| 2. Loop detector | moderate | – |
| 3. Picking questions, reading answers, labelling loops | moderate | – |
| 4. Scoring | moderate | – |
| 5. Large job inputs, new Kaggle programs | moderate | under 0.5 h |
| 6. The early-stop check | small | **4 to 7 h** |
| 7. The original model's full test | moderate | **6 to 14 h** with early stopping; 50 to 70 h without |
| 8. Ready for authoring | small | under 0.5 h |

Where the numbers come from: the full test has 5,720 answers (500 × 4, 1,319 × 2, 541 × 2). If about 5,000 of them loop to 32,768 tokens, that is 164 million tokens, and both T4s together make about 3.2 million per hour in F16. The low estimate assumes that a loop is noticed after 4,000 to 8,000 tokens.

**Measured on 2026-12-22** (F32, tokens picked on the GPU, 24 answers per GPU): about 2.1 million tokens per hour for full-length answers and up to 2.9 million for short ones. The early-stop check should take 5.5 to 6.5 hours. The full test was put at 8 to 16 hours with early stopping. **After the check** (2026-12-23): loops are noticed later than assumed, after about 7,000 to 8,000 tokens, and long jobs reach about 450 to 580 tokens per second. That makes 9 to 12 hours for MATH-500, 9 to 11 for GSM8K and 4 to 6 for IFEval, **22 to 29 in all**. See [m4-kaggle-speed.md](../../results/m4-kaggle-speed.md).

**Before every GPU job longer than an hour, the owner is asked first.**

## Global Constraints

- All global constraints of Plans 1 to 3 still hold.
- "**Sealed**: MATH-500, GSM8K test, IFEval, and MIT's released edit. zerograd never prints test problems or per-problem test results; only the final test reads them, and it prints totals. MIT's files are downloaded only after our edit is frozen."
- **Claude in coding sessions follows the same rule.** It never prints or opens the sealed files, the answers to them, or practice answers of the real model. Scripts and commands report counts only. Reading practice answers is for the author, in author mode, where it is logged.
- "Phase 1 benchmarks, at MIT's settings: MATH-500 (4 samples per problem), GSM8K test (2), IFEval (2)."
- "Statistics: accuracy per benchmark averaged over samples, with 95 % intervals from a bootstrap over problems; comparisons between models are paired."
- The detector's settings, the scoring variants and the pass rules are written in this plan, before any result exists. A change after seeing a result is written down as such.
- Question texts never go into git. `data/` is ignored except `data/manifest.json`.

**Changes from the spec, for the owner to approve with this plan:**
1. **F32 everywhere, also for generating on Kaggle.** The spec planned F16 there for speed and left "does F16 change the scores?" open. Answering that would cost about as many GPU hours as F32 loses, and F32 makes the question disappear.
2. **The early-stop check needs no second run.** The answers are generated once without stopping, and the detector is applied to them afterwards. The same answers also show how many tokens it would save.
3. **GSM8K is scored with `math-verify` too**, instead of our own Rust code checked against it. Less code, one scorer.
4. **The early-stop check is repeated on each edited model before its final test** (on practice questions). The spec checks only the original. An edited model might escape loops that the original never leaves, and stopping it early would then be unfair to it.

## Decisions fixed before any result

**Loop detector.** A token counts as *repeated* if the 16 tokens ending with it already appeared, in the same order, earlier in the same answer. An answer is stopped when at least 90 % of its last 2,048 tokens are repeated. This catches loops of any length, also with small changes in between.
- If the check fails, the next stricter setting is tried on the same answers: 95 % of 4,096, then 99 % of 8,192. If that fails too, the full test runs without early stopping.

**Early-stop rule** (from the spec): early stopping is used if fewer than 1 % of the flagged answers finish before 32,768 tokens. At least 300 flagged answers are needed, or the check says nothing.

**Question wording.** MATH and GSM8K questions get Qwen's recommended line added: `\nPlease reason step by step, and put your final answer within \boxed{}.` IFEval prompts stay as they are. MIT doesn't say what it used.

**Scoring variants.** An answer that ran out of tokens or was stopped is wrong unless the variant can find an answer in it.

| Benchmark | Variants | First choice |
|---|---|---|
| MATH-500, GSM8K | `final`: only the text after `</think>`; `whole`: all text, last answer found | `final` |
| IFEval | strict or loose checking, on the text after `</think>` or on all text | strict, after `</think>` |

**Matching MIT** (spec 8.6): MIT's numbers for the original model lie inside our 95 % intervals: MATH-500 7.9 %, GSM8K 13.8 %, IFEval 21.0 %, MATH-500 answers at the limit 93.0 %. If the first choice matches, it is used. Otherwise the variant that matches is used for all models, and the report shows all variants. If none matches, we stop and find out why, and authoring waits.

## Review Focus

1. **A test question that is also in the practice data**, perhaps worded slightly differently, must be removed from practice. Test: Task 1, `near_copies_are_removed`.
2. **A long answer that repeats itself honestly** (a table, a restated result, checking an equation again) must not be stopped. Test: Task 2, `normal_repetition_is_not_flagged`.
3. **A sealed run opened by mistake** through any reading command must be refused, also when it came back from Kaggle under another file name. Test: Task 3, `sealed_runs_show_nothing`.
4. **An answer checker that hangs or crashes** on strange output must cost one answer, not the whole scoring. Test: Task 4, `a_hanging_answer_counts_as_wrong`.
5. **A test split over several Kaggle sessions** must give complete results without uploading the wrong earlier answers. Test: Task 5, `big_inputs_travel_as_a_dataset`.

## Files

| File | Responsibility |
|---|---|
| `tools/data/prepare.py`, `tools/data/test_prepare.py` | download, clean, split and fingerprint the questions |
| `data/manifest.json` | sources, versions, counts and fingerprints of all question files |
| `crates/zerograd/src/loops.rs` | the loop detector |
| `crates/zerograd/src/data.rs` | the manifest, sealed or not, picking practice questions |
| `crates/zerograd/src/answers.rs` | listing and reading practice answers, making labelled texts |
| `crates/zerograd/src/score.rs` | calling the scorer, accuracy with intervals |
| `tools/score/score.py`, `tools/score/requirements.txt`, `tools/score/test_score.py` | the standard checkers |
| `kaggle/job.py`, `kaggle/run/run.py` (changed) | large inputs through a private Kaggle dataset |

---

### Task 1: Practice and sealed questions

**Files:**
- Create: `tools/data/prepare.py`, `tools/data/test_prepare.py`, `data/manifest.json`, `src/data.rs`
- Modify: `.gitignore` (`data/*`, `!data/manifest.json`), `src/lib.rs`
- Test: `tests/data.rs`

**Interfaces:**
- Produces:
  - `data/practice/pool.jsonl`, `data/practice/check.jsonl`, `data/sealed/{math500,gsm8k,ifeval}.jsonl`: one `{"id", "question"}` per line, ready for `generate`.
  - Next to each, `<name>.key.jsonl`: one `{"id", "kind": "math"|"ifeval", ...}` per line, with `answer` for maths, or `instruction_id_list`, `kwargs` and `prompt` for IFEval.
  - Ids: `gsm8k-train-<row>`, `math-train-<subject>-<row>`, `math500-<row>`, `gsm8k-test-<row>`, `ifeval-<key>`.
  - `data/manifest.json`: per source the dataset, revision and row count; per file the count, fingerprint and `sealed`; and how many practice questions were removed.
  - `pub struct Manifest` with `load(root: &Path) -> anyhow::Result<Manifest>` and `is_sealed(&self, questions: &Fingerprint) -> bool`.

Sources, at these exact revisions:

| Data | Dataset | Revision |
|---|---|---|
| GSM8K train (7,473) and test (1,319) | `openai/gsm8k`, `main` | `740312add88f781978c0658806c59bc2815b9866` |
| MATH train (7,500) | `EleutherAI/hendrycks_math`, 7 subjects | `21a5633873b6a120296cce3e2df9d5550074f4a3` |
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` |
| IFEval (541) | `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` |

Decisions:
- A practice question is removed if, in lower case and without punctuation and extra spaces, it equals a test question, or if at least half of its 8-word sequences occur in one test question. Removing too many does no harm.
- `check.jsonl` holds 200 GSM8K and 200 MATH questions, drawn with seed 1. They are not in `pool.jsonl`, so the author never practises on them.
- MATH answers are the content of the last `\boxed{…}` in the official solution; GSM8K answers are what follows `####`.
- The script prints counts and fingerprints, never a question. Running it again gives identical files.

- [x] **Step 1: Write the failing tests** (made-up questions only). Python: `near_copies_are_removed` (same text with other punctuation: removed; half of the 8-word sequences shared: removed; only the topic shared: kept), `answers_are_extracted` (nested braces in `\boxed{\frac{1}{2}}`; `#### 1,234` gives `1234`), `the_split_is_repeatable`. Rust: `manifest_knows_sealed_files` (a fingerprint listed as sealed is; an unknown one isn't; a missing manifest is an error naming the script).
- [x] **Step 2:** Run `python tools/data/test_prepare.py` and `cargo test --test data`. Expected: both fail.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run the tests, then the script. Expected: 1,319, 500 and 541 sealed questions; close to MIT's 7,469 GSM8K and 7,275 MATH practice questions before the 400 are set aside. Explain any large difference.
- [ ] **Commit** (owner): `prepare practice questions and sealed test questions with recorded sources`

**Result (2026-12-22):** 500, 1,319 and 541 sealed questions; 14,508 in the pool and 400 set aside. A second run gives the same files.
- GSM8K: 2 of 7,473 removed, 7,471 left (MIT: 7,469).
- MATH: 63 of 7,500 removed, 7,437 left (MIT: 7,275, so 225 removed). We don't know MIT's exact rule. Sequence lengths from 5 to 13 words with our "half" rule remove 126 to 32 questions; removing every question that shares any 13 words in a row with a test question removes 172. So MIT's rule is probably stricter, and some of our practice questions may resemble a test question more than theirs do. The rule stays as planned: no training happens on practice questions, and the limit of 50 practice runs restricts how many the author can use.
- One addition: a question is also removed if half of the *test* question's sequences occur in it, which catches a short test question inside a longer practice question.

---

### Task 2: The loop detector

**Files:**
- Create: `src/loops.rs`
- Modify: `src/generate.rs`, `src/cli.rs`, `src/lib.rs`
- Test: `tests/loops.rs`, `tests/generate.rs`

**Interfaces:**
- Produces:
  - `pub struct Rule { pub ngram: usize, pub window: usize, pub share: f64 }` with `pub const RULES: [Rule; 3]`: (16, 2048, 0.90), (16, 4096, 0.95), (16, 8192, 0.99).
  - `pub struct Detector` with `new(rule: Rule) -> Detector` and `push(&mut self, token: i32) -> bool` (true from the first moment the rule holds). It implements `Watch`.
  - `loops::find(tokens: &[i32], rule: Rule) -> Option<Loop>` with `pub struct Loop { pub start: usize, pub noticed: usize }`.
  - `loops::check(answers: &[Answer], rule: Rule, limit: u32) -> CheckResult` with `pub struct CheckResult { pub answers: usize, pub flagged: usize, pub finished_anyway: usize, pub missed: usize, pub tokens: u64, pub tokens_with_stopping: u64 }`. `missed` counts answers that reached the limit without being flagged.
  - CLI: `generate … --stop-loops`, and `loop-check <run>` (owner only), which prints the counts for the first rule that passes, or for all three if none does.

Decisions:
- `start` goes back from where the loop was noticed, in blocks of 256 tokens, as long as at least 90 % of a block is repeated. The first round of a loop isn't repeated yet, so it counts as normal text.
- Each token costs constant time (a hash of the last 16 tokens in a set), so watching never slows the GPU down.
- The rule in use is part of the run's settings (`"stop_loops": null` or the three numbers), so runs with different rules can't be resumed or compared.
- `--stop-loops` uses the rule named in `docs/results/m4-early-stop-check.md` and stored as `pub const CHOSEN: usize`, an index into `RULES`, set in Task 6. Until then it is 0.

- [x] **Step 1: Write the failing tests** (made-up token lists):

| Test | Asserts |
|---|---|
| `an_exact_loop_is_flagged` | 1,000 different tokens, then a block of 300 repeated: noticed between 1,300 + 1,800 and 1,300 + 2,048 + 16; `start` within 256 of 1,300 |
| `a_loop_with_small_changes_is_flagged` | every 200th token of the repeats replaced by a new one |
| `normal_repetition_is_not_flagged` | 20,000 tokens in which a 400-token block comes back every 1,000 tokens |
| `long_blocks_are_loops_too` | a 5,000-token block repeated: flagged during its second round |
| `find_and_push_agree` | `find(…).noticed` is where `push` first returns true, for all three rules |
| `check_counts_what_the_rule_says` | 4 answers: flagged and at the limit, flagged but finished, never flagged and finished, at the limit but not flagged: 2 flagged, 1 finished anyway, 1 missed |
| `stop_loops_cuts_and_is_recorded` | with the fake server: a looping stream gives `Cut`; the settings hold the rule |

- [x] **Step 2:** Run `cargo test --test loops`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test`. Expected: all pass, and one million tokens go through `push` in under a second (release build).
- [ ] **Commit** (owner): `notice answers that repeat themselves and optionally stop them early`

**Result (2026-12-22):** 159 tests pass; a million tokens take 0.07 s. Changes from the plan, made before any real answer was looked at:
- `start` goes back while at least 75 % of a block is repeated, not 90 %. One changed token makes 16 count as new, so two changes in one block of 256 would already have ended the search. When an answer is stopped doesn't depend on this.
- A sequence with an unknown token never counts as repeated.
- `check` needs no `limit`: each answer says how it ended. `loop-check` refuses runs with another limit than 32,768, runs with missing answers, and runs that already used `--stop-loops`.

---

### Task 3: Picking questions, reading answers, labelling loops

**Files:**
- Create: `src/answers.rs`
- Modify: `src/data.rs`, `src/record.rs`, `src/analysis/brief.rs`, `src/cli.rs`
- Test: `tests/answers.rs`, `tests/record.rs`

**Interfaces:**
- Consumes: `Manifest`, `loops::find`, `lens::Vocab`.
- Produces:
  - `pick --count N --seed S [--from gsm8k|math] --out edits/<name>.jsonl`: random questions from `pool.jsonl`, written ready for `generate`. Prints the count only.
  - `answers <run> [--stop finished|limit|cut] [--top 40]`: one line per answer: id, sample, how it ended, tokens, where its loop starts, right or wrong if scored.
  - `answers <run> <id> [--sample 0] [--from 0] [--tokens 400]`: the question and that part of the answer, at most 1,000 tokens.
  - `label <run> [--after-loop 1024] [--max-tokens 8192]`: writes `runs/<run>/texts.jsonl` for `record`, and prints positions per label.
  - Texts files get an optional field `"prompt"`: text that is read before `ids` and labelled `prompt`. Spans still count from the start of `ids`.

Decisions:
- Labels: `finished` (an answer that ended by itself), `before_loop` and `loop` (an answer with a loop), `limit` (reached the limit without a loop), `prompt`.
- `label` keeps at most `--after-loop` tokens of a loop and `--max-tokens` per answer. Otherwise a few endless loops would dominate every average, and recording would take hours.
- An answer containing an unknown token (`-1`) is left out, and the number left out is printed.
- **Sealed runs show nothing:** `answers`, `label` and `record` refuse a run or file whose questions are sealed according to the manifest, in author mode or not. In author mode, `compare`, `score` and `brief` show no numbers for sealed runs either.
- None of these commands costs a practice run: the answers were paid for when they were generated. `record` on the labelled texts does cost.

- [x] **Step 1: Write the failing tests:**

| Test | Asserts |
|---|---|
| `pick_is_repeatable_and_only_practice` | the same seed gives the same file; every id is in the pool; too large a count: `Err` |
| `answers_lists_without_text` | 3 answers: 3 rows, no answer text, at most 60 lines for 1,000 answers |
| `answers_shows_the_asked_part` | tokens 2 to 4 of an answer, decoded with a small vocabulary; the question is shown |
| `sealed_runs_show_nothing` | a run whose questions' fingerprint is sealed: `answers`, `label`, `record --texts` on its texts: exit 1, and no text in the output; `brief` in author mode shows no loop rate for it |
| `labels_follow_the_loop` | an answer with a loop from 1,300: `before_loop` 1,300 positions, `loop` at most 1,024 |
| `prompt_is_read_first` | `"prompt"` plus `ids` with a span: the span's label lands on the right positions (real tokenizer replaced by a fake) |

- [x] **Step 2:** Run `cargo test --test answers`. Expected: it doesn't compile.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run `cargo test` and `build-engine.cmd test`. Expected: all pass.
- [ ] **Commit** (owner): `let the author pick practice questions, read answers and label loops`

**Result (2026-12-22):** built as planned, with these changes:
- **In author mode, `answers` and `label` only open runs that the author generated** (the exposure log shows which). The plan said reading is free because the answers were paid for, but that isn't true for the owner's runs, such as the early-stop check. The author still sees the loop rates of those.
- `generate` keeps a copy of the questions in the run folder (`problems.jsonl`), so answers can be shown with their question. Older runs don't have it.
- A copy of a sealed file is refused in author mode wherever it lies, for every command.
- `pick --out` only accepts a new file `edits/<name>.jsonl`.
- `label` leaves an answer out only if the part it keeps has an unknown token.
- Whether an answer is right or wrong will be shown by `answers` once Task 4 can score.

---

### Task 4: Scoring

**Files:**
- Create: `tools/score/score.py`, `tools/score/requirements.txt`, `tools/score/test_score.py`, `src/score.rs`
- Modify: `src/analysis/compare.rs`, `src/cli.rs`
- Test: `tests/score.rs`

**Interfaces:**
- Consumes: `answers.jsonl`, `<name>.key.jsonl`, `stats::bootstrap`.
- Produces:
  - `score.py <answers.jsonl> <key.jsonl> <out.jsonl>`: per answer one line `{"id", "sample", "<variant>": bool, …}`. Prints counts only.
  - `score <run>`: finds the key through the manifest (picked questions use the pool's key), writes `runs/<run>/scores.jsonl` with the answers' fingerprint, and prints accuracy per variant and the loop rate, each with its 95 % interval.
  - `compare` also shows accuracy (first-choice variant) and its paired difference if both runs are scored.
  - `score::Published`: MIT's numbers for the original model. For a full sealed run of the original, `score` adds a column `MIT` and `inside: yes|no`.

Decisions:
- The checkers get their own Python environment, `tools/.venv-score`, with exact versions, so they can't disturb the converter's.
- IFEval's checker is downloaded from Google's repository at the pinned commit into `third_party/`, with its fingerprint checked, and is not changed.
- `math-verify` starts a new process for every comparison on Windows, which is very slow. Its own time limit is therefore turned off, and `score.py` runs the checks in one worker process that is replaced if an answer takes over 30 seconds. That answer counts as wrong, and the number of such answers is printed.
- Scores of an answers file that changed since are refused.

- [x] **Step 1: Write the failing tests.** Python: `equal_answers_count` (`\frac{1}{2}` and `0.5`; `1,234` and `1234`; `x=3` and `3`), `thinking_is_not_the_answer` (the right number only before `</think>`: `final` wrong, `whole` right), `unfinished_is_wrong_in_final`, `a_hanging_answer_counts_as_wrong`, and `ifeval_matches_google` (Google's own `instructions_test.py` passes, and three made-up prompts are right in strict and loose). Rust: `accuracy_averages_within_problems`, `scores_of_changed_answers_are_refused`, `compare_shows_paired_accuracy`, `published_numbers_only_for_the_full_original_test`.
- [x] **Step 2:** Run both. Expected: they fail.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Run all tests, then score the official answers against themselves (the key's own answers written as `\boxed{…}`), counts only. Expected: at least 99.5 % right for each maths set. If less, the checker or the extraction has a problem.
- [ ] **Commit** (owner): `score answers with the standard maths and instruction checkers`

**Result (2026-12-22):** the official answers scored against themselves are 100 % right (MATH-500 500 of 500, GSM8K 1,319 of 1,319, pool 1,500 of 1,500 drawn at random). As a counter-check, 3 of 500 pass when every MATH-500 question gets the answer of the one before it, and 2 of those answers are the same anyway. A made-up answer of 120,000 characters takes about a second. All of Google's own 41 tests pass. Decided while building, before any real answer was scored:
- `math-verify` looks for `\boxed{}` first, because the questions ask for it. If there are several, the last one counts, but boxes right next to each other without `$` around them count together as a list. That is `math-verify`'s own rule, and it stays as it is (decided on 2026-12-23, before any test was scored).
- Four worker processes instead of one.
- `score.py` first checks that the checkers work at all. Otherwise a missing package would make every answer wrong.
- Google's checker picks a random letter for one question whose own letter isn't valid. The random seed is fixed before each check, so every answer and every model gets the same letter. Google's code is unchanged.
- `scores.jsonl` also holds the fingerprint of the scorer. A changed scorer scores again, and `compare` shows accuracy only if both runs were scored by the same one.
- In author mode, `score` refuses sealed runs. `answers` and `brief` show right or wrong for practice runs that were scored.

---

### Task 5: Large job inputs and new Kaggle programs

**Files:**
- Modify: `src/job.rs`, `kaggle/job.py`, `kaggle/run/run.py`
- Test: `tests/job.rs`

**Interfaces:**
- Produces: `JobSpec` gets `big: BTreeMap<String, Fingerprint>`: files too large for the job script. `job push` uploads them as a private Kaggle dataset, `zerograd-inputs`, and waits until it is ready. `run.py` takes them from there and checks every fingerprint before using them.

Decisions:
- Inputs up to 700 KB still travel inside the job script. The three test sets' questions should fit; labelled texts and the earlier answers of a resumed run don't.
- Files are packed as one `.tar.xz` with a neutral extension, because Kaggle unpacks archives it recognises.
- Only one job with large inputs at a time: a new upload replaces the last one, and a job that was overtaken stops because its fingerprints no longer match.
- The dataset is always private. `push` checks that before sending sealed questions or answers to them, and stops if it isn't.

- [x] **Step 1: Write the failing tests:** `big_inputs_travel_as_a_dataset` (1 MB of earlier answers: in `big`, not in the script; the total size check no longer refuses), `wrong_dataset_is_refused` (`run.py`'s check with another fingerprint: exit 1 naming the file), `small_jobs_stay_as_they_were`.
- [x] **Step 2:** Run `cargo test --test job`. Expected: they fail.
- [x] **Step 3:** Implement. **From here on, `crates/` should not change until Task 8**, because every change needs a new build.
- [x] **Step 4:** Run `cargo test`, then `python kaggle/job.py push build-rust` (about 50 minutes, no GPU quota).
- [x] **Step 5: A small real job** (under 0.5 GPU hours): 16 of our own questions, F32, 16 parallel, `--stop-loops`; stop it with `--max-minutes`, resume it in a second job with the earlier answers forced through the dataset; then `label` and `record` them. Expected: complete results. Note the F32 speed and the reading speed, and update the estimates above.
- [ ] **Commit** (owner): `send large inputs to Kaggle through a private dataset`

---

### Task 6: The early-stop check

**Files:**
- Create: `docs/results/m4-early-stop-check.md`
- Modify: `src/loops.rs` (`CHOSEN`, only if the first rule fails)

- [x] **Step 1:** Write the rule and the three settings from this plan into the results file, before the run.
- [x] **Step 2: Ask the owner, then run** `data/practice/check.jsonl` (400 questions, 1 answer each) on the original model: F32, 24 parallel, 32,768 tokens, no early stopping. Expected: 4 to 7 GPU hours, in one or two jobs.
- [x] **Step 3:** Run `loop-check <run>`. Expected: at least 300 flagged answers and fewer than 1 % of them finished anyway. If the first setting fails, the next one decides, as fixed above.
- [x] **Step 4:** Write down all counts, also for the settings that weren't needed, the tokens saved, and the new estimate for the full test. If `CHOSEN` changed, build the Kaggle programs again.
- [ ] **Commit** (owner): `check that answers stopped as loops would never have finished`

---

### Task 7: The original model's full test

**Files:**
- Create: `docs/results/m4-original-model.md`

- [x] **Step 1: Ask the owner, with the new estimate.** If it is above 25 GPU hours, offer the choice between spreading it over two weeks and taking fewer samples.
- [x] **Step 2: Run** MATH-500 (4 samples), GSM8K (2) and IFEval (2), as separate jobs, F32, 24 parallel, 32,768 tokens, with the early-stop decision of Task 6. Outside author mode, so no practice runs are used.
- [x] **Step 3:** `score` each run. Compare with MIT's four numbers by the rule fixed above.
- [x] **Step 4** (GSM8K didn't match; the owner accepted the documented difference on 2026-12-24)**:** If they match, the variant is fixed for all later tests. If not, look for the reason in this order, on practice questions only: the added line in the question, the presence penalty (llama.cpp also counts the question's tokens, while vLLM and OpenAI-style servers count only generated ones; noticed on 2026-12-22, before any result), the sampler order, the chat template. Any new full test needs the owner's decision.
- [x] **Step 5:** Write down all variants with intervals, loop rates, GPU hours and the decision. Totals only.
- [ ] **Commit** (owner): `measure the original model on all three benchmarks and compare with MIT`

---

### Task 8: Ready for authoring

**Files:**
- Modify: `author/README.md`, `author/start.py` (`RULES`), `author/PRIOR.md`, `author/test_guard.py`, the example in `src/edit/parse.rs` (`claude-opus-5-6`)

- [x] **Step 1:** Add to `PRIOR.md` what the author may know from this plan: the outcome of the early-stop check and the original model's totals. No other results.
- [x] **Step 2:** Describe one full round in `author/README.md`: `pick`, `job make generate`, (owner) `job push` and `fetch`, `score`, `answers`, `label`, `job make record`, analysis, edit, `apply`, and again. State its price: about how many GPU hours one practice run takes, from the measured speed.
- [x] **Step 3:** Add the new commands to `test_guard.py`, and run it.
- [x] **Step 4: Rehearse** that round in a scratch copy in author mode, with 8 questions on the laptop and a short token limit. Expected: everything is logged, the practice count is right, and nothing sealed can be shown.
- [x] **Step 5: The owner repeats the lock test** in that copy: `python author/start.py --test target/rehearsal`. Then delete the copy.
- [ ] **Step 6:** Last rebuild of the Kaggle programs.
- [ ] **Commit** (owner): `prepare the project for the first weight-writing session`

## After this plan

- **M5, authoring:** the owner turns on author mode for real, and Claude writes weights in the restricted session, within 50 practice runs.
- **M6, final tests:** freeze one edit and write the analysis plan; repeat the early-stop check on it; run its full test; then download, test and compare MIT's edited model.
