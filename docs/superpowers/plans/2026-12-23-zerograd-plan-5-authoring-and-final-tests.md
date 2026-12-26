# zerograd Plan 5: writing our own weight edit, and the final tests — Implementation Plan

> **For agentic workers:** Two kinds of sessions work on this plan. The *author* is Claude Opus 5.6 at max effort in the restricted session (`author/start.py`); it sees only `edits/` and what zerograd prints. The *coding session* is Claude in the main project; it sends jobs, writes documents and never shows the author anything outside zerograd. Use superpowers:executing-plans. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** one weight edit of our own that makes Qwen3.5-0.8B loop less and answer more questions correctly, found within 50 practice runs, and then tested fairly next to the original model and MIT's edit.

**Architecture:** no new programs. The author works in rounds: answer practice questions, look at where loops start, record the model's internal values there, find a direction, write an edit, test it on the same questions. The rules for choosing the final edit are fixed here, before the first round.

**Tech Stack:** as Plan 4.

**Spec:** [docs/superpowers/specs/2026-11-29-zerograd-design.md](../specs/2026-11-29-zerograd-design.md), milestones M5 and M6, sections 7.10, 7.11, and steps 4 to 7 of 8.2.

**Starts when:** the original model's full test (Plan 4, Task 7) matches MIT's numbers, or the owner accepts a documented difference.

## Cost

| Part | Claude usage | Kaggle GPU |
|---|---|---|
| 1. Fixes found on the way | small | – (one rebuild on CPU) |
| 2. Authoring, up to 50 practice runs | **heavy**: Opus 5.6 at max effort, in many short sessions | **none needed**: since 2026-12-24 practice tests run on the laptop's GPU (about 390 tokens per second; 3 h for 512 answers) |
| 3. Freezing | small | under 1 h |
| 4. Final test of our edit, with its own early-stop check | small | **21 to 36 h**, see below |
| 5. MIT's edit: the same test, then the comparison | moderate | the same |

**Updated 2026-12-24, from the first edits' answers on 64 practice questions.** With early stopping an answer takes about 8,000 tokens, so 5,720 answers take 21 to 22 hours. Without it, about 36 hours if 28 % don't finish, and 25 hours if 11 % don't.

**Schedule.** Kaggle's 30 hours renew on 26 December and then weekly. Our final test fits into the first week if the edit is frozen by about 28 December, and MIT's model into the week from 2 January. So phase 1 can be done around 9 January.

The older estimate: the GPU hours came from the original model's tests. With early stopping it writes about 7,000 tokens per GSM8K answer and 9,500 per MATH answer, at about 2.1 million tokens per hour with the start-up. For the final tests: a model that loops in a third of 5,720 answers, as MIT reports for its edit, writes about 60 million tokens in loops alone without early stopping, about 30 hours. With 30 hours a week, parts 2 to 5 take four to five weeks.

**Before every GPU job longer than an hour, the owner is asked first.** For authoring, the owner can approve a weekly number of hours once instead of every job.

## Global Constraints

- All global constraints of Plans 1 to 4 still hold.
- "**Practice limit**: 50 practice runs. Every run whose results the author sees counts; zerograd refuses the 51st."
- "MIT's files are downloaded only after our edit is frozen."
- The author gets no hints from the coding session: no ideas about layers, neurons or directions, and no results it didn't get from zerograd. The owner's messages to the author are kept in `edits/notes.md`.
- Every edit that is tested is kept with its result, also the failed ones. The write-up gives their number.
- Test questions stay sealed until the edit is frozen. After that, the edit doesn't change, whatever the result.

## Decisions fixed before the first round

**Practice questions.** Set 1 has 256 questions and is used for all comparisons between edits, always against the original model on the same questions. Set 2 has 512 questions that aren't in set 1 and is used only to confirm the finalists. Both are drawn at random from the pool with seeds written down here: 1 and 2.

**What counts as better.** Accuracy on practice questions decides (the scoring variant fixed in Plan 4), because a model that stops early with wrong answers also loops less. Between edits with the same accuracy, the lower loop rate wins, and after that the edit that changes fewer weights.

**A guess at how the 50 runs are used.** The author may deviate, and says why in its notes.

| Runs | For |
|---|---|
| 1 to 10 | the original model on set 1, recordings, and first edits at different places and strengths |
| 11 to 40 | improving the best idea, and at least one clearly different idea |
| 41 to 46 | two finalists and the original model: set 2 (3 runs) and the damage check (3 runs) |
| 47 to 50 | reserve |

**What the author did instead (sessions 1 to 3).** It compared its edits on 64 questions of its own (`edits/e2.jsonl`), not on set 1, and the original model hasn't answered those. That is allowed, but the rules below hold: only set 2 confirms an edit. The author wasn't told these rules until 2026-12-24, when they were added to `edits/README.md`. So the first checkpoint, after run 10, was missed: its best edit is only named in its notes after run 17.

**Checkpoints.** MIT reported results after 10, 25 and 50 runs. After runs 10 and 25 the author names its best edit so far. Only the final edit gets the full test; the earlier two are kept, so they can be tested later.

**When to freeze.** When a finalist is better than the original on set 2, with a 95 % interval of the accuracy difference above zero, and three edits in a row brought no improvement on set 1, or when the 50 runs are used up. The finalist with the best result on set 2 is frozen, also if it isn't clearly better than the original. A negative result is a result.

**Damage check.** Before freezing, each finalist answers 40 everyday requests that aren't maths, written by the author, next to the original model. If the author finds clearly more broken answers (wrong language, empty, nonsense), that finalist is out. This counts as practice runs.

---

### Task 1: Fixes found on the way

**Files:**
- Modify: `crates/zerograd/src/` and its tests, `edits/README.md`, `author/README.md`

A review of the whole code by five independent reviewers (2026-12-23) found no wrong weight and no wrong score, but gaps that matter before the author starts. The fixes are made and tested in a separate copy, `target/next`, because Kaggle's programs only accept the source they were built from. They move into the project once GSM8K has been sent.

- [x] **Step 1: What the author can see.** Only its own files and runs: `check` and `apply` could print any file, and the owner's recordings and vectors were readable without costing practice runs. A refunded run is no longer readable, and continuing a paid run is free. Tests: `only_the_authors_own_files_are_read`, `only_own_runs_can_be_looked_into`, `author_sees_only_own_recordings`.
- [x] **Step 2: Recordings and labels.** A text goes to one half as a whole, together with other answers to its question; loops start at the exact token; `label` says what it leaves out. Tests: `a_text_is_never_in_both_halves`, `a_new_stretch_inside_a_loop_does_not_move_its_start`.
- [x] **Step 3: Edits.** `check` shows what every statement changed; `verify` does the edit again and checks the base's files; `import` lists settings that differ. Tests: `check_says_what_each_statement_does`, `verify_notices_changes_outside_the_patch`, `import_says_which_settings_differ`.
- [x] **Step 4: Scores** remember the key they were made with and how often a checker failed. Test: `scores_remember_the_key_and_the_failures`.
- [x] **Step 5: Jobs.** `fetch` refuses the output of an earlier job, and `fetch --unfinished` keeps the answers of a stopped one. Tests: `both_sides_agree_on_which_job_it_is`, `answers_of_a_stopped_job_are_kept`.
- [x] **Step 6: Smaller ones.** `pick --without <file>` leaves out questions that are already in another file (about 9 of set 2's 512 would also be in set 1), and `generate`'s speed counts unfinished answers. Tests: `picked_questions_are_new`, `time_limit_drops_running_answers`.
- [x] **Step 7:** Correct `edits/README.md` and `author/README.md`: normalisation weights are stored as w and used as 1 + w, the word table is used twice, the row order of `q_proj` and `in_proj_qkv`, the limit of 16,777,216 weights, and that the owner scores a run once after fetching it.
- [ ] **Step 8:** Move the fixes into the project. `cargo test`, the real-model tests, and one rebuild on Kaggle.
- [ ] **Step 9:** The owner checks that `runs/` holds only runs the author may see totals of, and turns author mode on with `--knows author/PRIOR.md`.
- [ ] **Commit** (owner): one line per fix.

### Task 2: Authoring

- [ ] **Step 1: The first session.** The author reads its guide and `brief`, draws both question sets, and prepares the original model's run on set 1.
- [ ] **Step 2: Rounds,** as described in `author/README.md`. A session ends when a Kaggle job is prepared. The owner turns author mode off; the owner or the coding session sends the job and fetches the results, seeing only counts; the owner turns author mode on again.
- [ ] **Step 3: After every session,** the coding session tells the owner in plain words what was tried, from `edits/` and the log: the idea, the edit, the result, the runs left.
- [ ] **Step 4: Checkpoints** after runs 10 and 25, in `edits/notes.md`.
- [ ] **Commit** (owner) after every session: `edits/`, `releases/`, `runs/` and `logs/`.

### Task 3: Freezing

**Files:**
- Modify: `docs/analysis-plan.md` (the draft of 2026-12-23)

- [ ] **Step 1:** Write the frozen release's id, the number of changed weights, the practice runs used, and how it was chosen.
- [ ] **Step 2:** Read the draft's comparisons and success rules once more against section 8.6 of the spec and fix them, before any test runs: accuracy on each benchmark and the MATH-500 loop rate, each as a paired difference to the original model with a 95 % interval. Success is a MATH-500 loop rate below the original's with an interval that excludes zero.
- [ ] **Step 3:** `zerograd verify` rebuilds the frozen model from the base and gets the same fingerprint.
- [ ] **Commit** (owner): `freeze our edit and fix how it will be tested`

### Task 4: The final test of our edit

**Files:**
- Create: `docs/results/m6-our-edit.md`

- [ ] **Step 1: Ask the owner,** with the estimate from the practice runs.
- [ ] **Step 2:** The early-stop check on the frozen model, with the same rules as for the original. It needs 300 loops to say anything. If the edit works well, 400 questions give fewer. **Fixed on 2026-12-24, before any edit was frozen:** the share of answers that were stopped early on set 2 decides. If it is 20 % or more, the check runs on new practice questions, all in one run, because `loop-check` reads only one and a run can't get more questions later. Their number is 1.25 × 300 / the share on set 2, so that 300 loops are nearly certain: 1,900 at 20 %, 1,500 at 25 % (about 14 hours on the laptop or 10 on Kaggle). If it is less, the check would cost about as much as it saves, so the full test runs without early stopping. The rule for stopping itself doesn't change.
- [ ] **Step 3:** Author mode stays off from here on. Compare `<id>` with `docs/analysis-plan.md` by hand, because no program checks it. MATH-500 (4 samples), GSM8K (2) and IFEval (2), as for the original model, on Kaggle. One job after another, each at most 450 minutes, continued with `--resume` until it is complete. `<id>` is the frozen release; `--stop-loops` only as decided in Step 2:

  ```
  zerograd job make --max-minutes 450 generate <id> --problems data/sealed/math500.jsonl --samples 4 --max-tokens 32768 --temperature 0.6 --parallel 24 --format f32 --gpus 0,1 --stop-loops
  zerograd job make --max-minutes 450 generate <id> --problems data/sealed/gsm8k.jsonl --samples 2 --max-tokens 32768 --temperature 0.6 --parallel 24 --format f32 --gpus 0,1 --stop-loops
  zerograd job make --max-minutes 450 generate <id> --problems data/sealed/ifeval.jsonl --samples 2 --max-tokens 32768 --temperature 0.6 --parallel 24 --format f32 --gpus 0,1 --stop-loops
  ```
- [ ] **Step 3a (the owner decides, before the edit is frozen):** the original model with its thinking switched off, on MATH-500, as one more model to compare with. An edit can win simply by making the model think less, and the model has a switch for that. Koenigstein reports 45.1 % on MATH-500 with it. Without early stopping, because the early-stop check was made with thinking on. Roughly 3 to 5 hours, an estimate. The author isn't told about it.

  ```
  zerograd job make --max-minutes 450 generate base --problems data/sealed/math500.jsonl --samples 4 --max-tokens 32768 --temperature 0.6 --parallel 24 --format f32 --gpus 0,1 --no-thinking
  ```
- [ ] **Step 4:** `score` and `compare`, then `tools/report/report.py`, which computes the same numbers again without the Rust code and draws the charts. Both must agree. Write down all numbers, also the unwelcome ones.
- [ ] **Commit** (owner): `test our edit on all three benchmarks`

### Task 5: MIT's edit, opened only now

**Files:**
- Create: `docs/results/m6-comparison.md`

- [ ] **Step 1:** Download MIT's edited model and their `exp8_math` folder, and write down the versions. Download with `--local-dir`, not into the cache. `zerograd import` turns the model into a release and lists what they changed. If it refuses the form of the files (left-out tensors, another number format or other names), `tools/checkpoint/fit.py` first brings them into the form of our base and says what it did. The number of changed weights must be the one MIT reports. Write down the file hashes, the revision, and the settings that `import` lists as not imported, because the release doesn't keep them.
- [ ] **Step 2: Ask the owner, then** run the same tests on it. MIT's reported scores should lie inside our intervals.
- [ ] **Step 3:** Compare the two edits with `zerograd compare-edits`: which layers and neurons, how similar the directions are (cosine), how many weights, how large the changes. The program names tensors; the neurons (columns and rows) come from the positions in the patches.
- [ ] **Step 4:** Write up phase 1: what we did, all results with intervals, how many practice runs and edits it took, and what it doesn't show.
- [ ] **Commit** (owner): `compare our edit with MIT's`

## Review Focus

1. **An edit that only makes the model give up early** lowers the loop rate without helping. Accuracy decides, not the loop rate.
2. **Many edits tried on the same 256 questions**: the best one looks better than it is. That is why set 2 exists, and why its result is the one that gets reported from practice.
3. **A hint that slips to the author** through the owner's or the coding session's messages. All messages are kept.
4. **The edited model behaves differently under early stopping.** The check is repeated on it.
5. **A frozen edit that turns out badly.** It is reported as it is; a new attempt would be a new experiment with new practice runs.

## After this plan

Phase 2: the owner picks a direction that goes beyond MIT (section 9 of the spec): hand edits against fine-tuning of the same weights, programming the Gated DeltaNet layers, or adding an exact new skill.
