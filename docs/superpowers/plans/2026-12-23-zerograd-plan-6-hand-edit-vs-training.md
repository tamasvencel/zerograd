# zerograd Plan 6: our hand edit against training on the same weights — Implementation Plan (draft)

> **Draft. Nothing here starts yet.** It depends on Plan 5 being finished (a frozen hand edit with its test results) and on the owner's answers to section 9 of the design:
>
> | Question | If the answer changes the plan |
> |---|---|
> | 1. Is this the first step after phase 1? | If another direction comes first, this plan waits, and Task 1 is repeated when it starts, because library versions will have moved. |
> | 2. Is *Other weights* worth its share? | If not, its lines in Tasks 2, 5 and 6 go, which saves about 22 to 34 GPU hours. Then we can't say whether *where* we edit matters. |
> | 3. Are two to four weeks of quota acceptable? | This plan needs 82 to 124 hours, so three to a little over four weeks. If that is too much, use the savings listed under "Cost", in that order. |

> **For agentic workers:** Use superpowers:executing-plans. Never run git; the owner handles all git operations. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** find out whether training finds better values than our hand edit for exactly the same weights, and whether those weights were a good choice.

**Architecture:** a small PyTorch program trains only the listed weights on Kaggle and sends back a patch: the new values and their positions. zerograd refuses the patch if it touches any other weight, turns it into a release labelled `trained`, and tests it like every other model.

**Tech Stack:** as Plan 5, plus on Kaggle: the preinstalled PyTorch, `transformers==5.27.1` (the version our reference check uses) and `safetensors==0.8.0`. No TRL, no PEFT (reasons below).

**Spec:** [the design of this comparison](../specs/2026-12-23-hand-edit-vs-training-design.md); overall: [zerograd design](../specs/2026-11-29-zerograd-design.md), section 9 A.

## Words

- **Gradient**: for each weight, which way to change it so that the training goal gets better. Training is many small steps along gradients.
- **Learning rate**: how large those steps are.
- **Loop start**: the first token of the first repeat, as `loops::find` reports it.
- **Places**: the list of weights a model may change (tensor name and position).

## Cost

Measured so far: MATH-500 on the original took 19 million tokens in 9 GPU hours, so **2.1 million tokens per hour** with start-up. The original writes about 8,350 tokens per practice answer with early stopping. Trained models are assumed to write 5,000 (if training works) to 8,350 (if it doesn't). An hour means one hour of the session with both T4s.

| Part | Arithmetic | GPU hours |
|---|---|---|
| 1. Trial | | 1 |
| 2. Answers to train on | 1,024 × 8,350 = 8.6 M tokens | 4 |
| 3. *Same weights*: 8 settings, then 3 seeds | training 4 × 1.4 + 4 × 0.4 + 2 × 1.4 = 10; answers 8 × (0.6 to 1.0) + 3 × (1.2 to 2.0) = 8.4 to 14 | 18 to 24 |
| 4. *Same direction* and *Other weights*: 4 settings, then 3 seeds, each | training 6 × 1.4 = 8.4; answers 4 × (0.6 to 1.0) + 3 × (1.2 to 2.0) = 6 to 10; times 2 | 29 to 37 |
| 5. Early-stop check on 3 trained models | 400 answers without stopping: 5.7 h for the original, about half if few loop; times 3 | 9 to 17 |
| 6. *Same weights*: MATH-500, GSM8K, IFEval | 2,000, 2,638 and 1,082 answers: 4.8 to 9 + 5 to 8.8 + 1.5 to 4.6 | 11 to 22 |
| 7. The other two: MATH-500 | 2 × (4.8 to 9) | 10 to 18 |
| 8. Side effects on ordinary text | | 0.5 |
| **Together** | | **82 to 124** |

**Where 1.4 hours per training comes from.** Measured on a T4 (second trial, 2026-12-24), applied to the lengths of real loops: about 665 of 900 loops start within 8,000 tokens. A step takes 13 s per example on average, so 600 examples take 2.2 hours. The pass of the original over all loops takes 0.5 hours, and the looks at the held-out examples another 0.5. That is 3.2 hours on one T4, or 1.6 for the session, because two trainings run side by side. Trainings in one job share the original's pass, which brings it to about 1.4. Training on right answers takes about 0.4.

**Since 2026-12-24, practice answers can run on the laptop's GPU** (rows 2 to 4: 24 to 38 of the hours above, which take 37 to 57 hours there). That leaves **58 to 86 hours for Kaggle, two to three weeks**. The training itself stays on Kaggle: the laptop's card has 8 GB, too little for 8,000 tokens.

**Savings, in this order:** no early-stop check for the two models of row 7, only with the owner's agreement, because it departs from a rule we fixed (6 to 11 h); one seed instead of three for *Other weights* (about 5 h); leave out *Same direction* (22 to 34 h with its tests). *Same weights* stays complete.

**Before every GPU job longer than an hour, the owner is asked first.** Claude usage is moderate: one coding stretch (Tasks 1 to 3), then short sessions.

## Suggested changes after reading the related studies (the owner decides)

1. **Add the original with thinking off, and base *Retry* on it** (about 3.5 GPU hours). With thinking on, nine of ten answers don't finish, so *Retry* on the existing answers would be a weak opponent. Recommended. `generate --no-thinking` does it since 2026-12-26, and Plan 5, Task 4, Step 3a may already have made this run.
2. **Move the learning rates up**, to 0.00003, 0.0001, 0.0003 and 0.001. The highest rate of our list is the one that worked in the closest study, so the best one may lie at the edge. Costs nothing. Recommended, and more clearly since 2026-12-25: one step moves a weight by about the learning rate, and one pass is about 75 steps. The columns that the newest hand edit changed moved by 0.016 per weight on average, so training needs at least 0.0002 to get that far, and only the highest of the old four rates does.
3. **Train way 2 on right answers written with thinking off.** There are many more of them, and they are short. But the hand author didn't have them, so it would no longer be the same evidence. Not recommended for the main comparison.

4. **Two unfair spots, if the frozen edit still has them** (found on 2026-12-25 in the newest practice edit). Both are decided before the first training.
   - *Single weights that the hand edit moved very far.* One weight was changed by 6.1; training at the highest rate reaches about 0.08. Recommended: leave the training as it is, and say in the write-up that training can't make such a change.
   - *Rows of the word table.* The hand edit scales the rows of three words. *Other weights* would draw three of 248,320 rows, mostly of words that never occur, so most of its weights would do nothing. Recommended: draw them from words that occur in the training answers. This needs a change in `places.rs` and a rebuild.

Already part of the plan from here on:
- ***Other weights* depends on *n*.** In Syed's study, random places failed with 1,398 weights and worked with 139,750. Before the first training we write down what we expect for our *n*.
- **For every model** we report loops, finished answers, and accuracy among finished answers. Fewer loops alone can mean that a model gives up early. The training log also says how often the end of thinking is among the preferred tokens.

## Global Constraints

- All global constraints of Plans 1 to 5 still hold. The hand edit stays frozen, whatever training shows.
- Training uses only the practice pool. `examples` and `job make train` refuse a run on sealed questions (`data::sealed_run`). Sealed questions are used in Task 6 only, after all models are frozen.
- Training never sees answers of the hand-edited model or of MIT's.
- Every setting and seed that is trained is kept and reported, also failed ones.
- Kaggle jobs stay under 480 minutes, as in `job.rs`. We found no official page with the session limit; other sources say 9 or 12 hours.

## What we checked about the libraries (2026-12-23)

| Fact | Source | What follows |
|---|---|---|
| transformers 5.27.1 has Qwen3.5, supports saving memory by recomputing layers (*gradient checkpointing*), and has a plain PyTorch version of the Gated DeltaNet that works in blocks of 64 tokens and always in F32 | [source, v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py) | Training should work without extra packages. |
| If `fla` (the fast DeltaNet code) is installed, transformers uses it by itself | [source](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py), [fla 0.6.2](https://pypi.org/project/flash-linear-attention/0.6.2/) | Whether it is installed must be recorded, since it can change results. |
| With gradient checkpointing, transformers drops the model's memory of earlier text (the *cache*) with only a warning | [source](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/modeling_layers.py) | The fallback in Task 1 must run without checkpointing. |
| transformers leaves out the `mtp.*` tensors when loading (20 million weights in our file) | same model source | A model saved with `save_pretrained` would lack them, and `import` would refuse it. So we send back a patch, not a model. |
| TRL 1.20.0 knows Qwen3.5's chat format, and its DPO trainer compares pairs of whole continuations | [templates](https://github.com/huggingface/trl/blob/v1.20.0/docs/source/chat_templates.md), [DPO](https://huggingface.co/docs/trl/v1.20.0/en/dpo_trainer) | Usable, but we need a goal at a single token, for hand-picked weights. |
| PEFT's LoRA adds a product of two small matrices to a whole matrix | [docs](https://huggingface.co/docs/peft/package_reference/lora) | It can't keep to a list of single weights. |
| Liquid AI trains only the token where a loop starts. They advise producing 15,000 to 20,000 examples and training on at most 70 % of them, and warn that training too long creates new loops | [post](https://www.liquid.ai/blog/antidoom), [code, Apache-2.0](https://github.com/Liquid4All/antidoom) | Same idea, our own small version. We will have about 900 examples. |
| PyTorch's current CUDA 13 packages support the T4's generation (Turing) | [release notes](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) | Kaggle's PyTorch should run on it. |

**Not confirmed, so Task 1 checks it:** Kaggle's PyTorch version; whether `fla` 0.6.2 runs and is faster on a T4 (its documentation names no T4 and no F32 test); the seconds and memory per example; whether gradients through the plain DeltaNet code are right at this length.

## Decisions fixed before the first training

**Which weights get gradients.** None of the model's own tensors. All are loaded frozen in F32. For each matrix in the places list, a small list of *changes* (one number per allowed weight, starting at 0) is added to the matrix at those positions while computing. Only these changes are trained. The optimizer (Adam, no weight decay) knows nothing else, so it can't move anything else.

**How the others stay bit-identical.** Three separate guards: the optimizer holds only the changes; the program writes only listed positions into the patch, next to the old bits; and `import` checks the old bits against the base and refuses any position that isn't listed. The release is then built from the original file plus the patch.

**The places.**
- *Same weights:* every weight that differs between the base and the frozen edit, over all its parents (`release::chain`), not only its last step. *n* is their number.
- *Same direction:* each edited column w becomes w − s(v̂·w)v̂ if the edit uses `remove`, or w + s·v̂ if it uses `add`. v and s are trained, with as many directions and strengths as the hand edit has. s starts at 0. v starts at the best direction for the first examples, because small steps hardly turn a random one. s counts √(column length) times, so that one step moves a column about as far as in *Same weights*. The list of places holds the edited columns as a whole (`places --whole-columns`), so this model may change slightly more than *n* weights. Dropped if the edit has another form.
- *Other weights:* as many matrices of the same kind, with as many columns in each, drawn at random over all layers, without any hand-edited column. Each of the three seeds draws its own places, so the result isn't one lucky draw. If the edit changes rows or single weights, those are drawn instead.

Only BF16 weights can be listed. `A_log` and `linear_attn.norm.weight` are F32 in the original's file, so neither an edit nor a training can change them.

**Precision.** Everything in F32: T4s have no BF16, and F32 is what we test with. At the end the new values are rounded to BF16. A change can vanish in rounding (near 0.01, neighbouring BF16 values are 0.00006 apart), so the program reports how many did, and measures its training goal again after rounding.

**Memory (an estimate).** Model 3.0 GB. With gradient checkpointing, about 0.1 MB per token for what is kept, plus about 0.3 MB per token for the layer being recomputed: 2.2 GB for 5,500 tokens, 4.8 GB for 12,000. With 1 GB for CUDA that makes 6 to 9 GB of 16. Without checkpointing it would be about 7 MB per token, so 2,048 tokens would nearly fill the card. Scores are computed only for the token needed (`logits_to_keep`); for all 5,500 tokens they alone would take 5.5 GB.

**Data.** The hand author's set 1 (256 questions), four answers each from the original model with early stopping: about 900 loops and 100 finished answers, going by the early-stop check. The author's set 2 (512 questions) is never trained on.

**Two ways to train.**
1. *Preference at the loop start.* The text up to the loop start goes in; only the next token counts. *r* is the token that began the loop. The alternatives *c* are the original model's other tokens among its 20 likeliest, after the presence penalty as in generation, without broken characters. With z for the model's score of a token and z⁰ for the original's:

   goal = average over c of −log σ((z_c − z_r) − (z⁰_c − z⁰_r)) + KL(original ‖ model) over all other tokens

   The second part keeps the rest as it was. One pass over the examples, 8 per step. A tenth of the questions is held out; training stops when 35 % of all pairs of an alternative and *r* go to the alternative, the measure and the value Liquid AI reports. If the original already reaches that, the rule isn't used. This is our own version, not their method.
2. *The model's own right answers.* Ordinary next-token training on finished answers that were scored right, three passes, one answer per step. The scores are computed in pieces of 1,024 tokens to save memory.

**Length.** Examples above 8,000 tokens are left out and counted, for all models alike, because 10,000 don't fit into a T4. In the early-stop check that leaves out 26 % of the loops, the ones that start late. The write-up says so.

**Settings.** Four learning rates, 0.00001, 0.00003, 0.0001 and 0.0003, for each way: 8 settings for *Same weights*. The other two models use the better way and get the same four learning rates, so no model gets more tries within its way. Task 1 may move the four rates together by one fixed factor, never by looking at answers.

**Choosing without peeking.** Every setting answers the first 256 questions of set 2. The best accuracy wins, then the lower loop rate, then the smaller learning rate. The winner is trained with two more seeds, and all three answer all of set 2. The seed with the middle accuracy is frozen. The hand author compared edits on set 1 and used set 2 only for finalists; training gets more looks at set 2, because set 1 is its training data. The write-up says so.

**Same amount of evidence.** Before Task 4, count the answers behind the author's practice runs. *Same weights* uses 1,024 + 8 × 256 + 3 × 512 = 4,608. If the author used fewer, the training answers are cut first, then the learning rates to three.

---

### Task 1: Can a T4 train this model? (a trial, at most one GPU hour)

**Files:**
- Create: `kaggle/train-check/job.json`, `kaggle/train-check/run.py`, `docs/results/m7-training-trial.md`

- [x] **Step 1:** Search again for studies that did the same, and read the four works in section 2 of the design in full. Look the versions above up again and pin them.
- [x] **Step 2:** On the laptop's CPU, with 200 tokens: compare a few gradients from PyTorch with ones measured by changing a weight slightly and computing again.
- [x] **Step 3: Ask the owner, then run on Kaggle.** Uses made-up text and, as places, 64 random columns of one `down_proj` in the first layer (the most expensive case). Print the versions, the supported GPU types and whether `fla` is there. Measure seconds and peak memory for one full step at 2,048, 5,500 and 12,000 tokens; then again with `flash-linear-attention==0.6.2` (the package that contains `fla`), and the difference between both results.
- [x] **Step 4:** Decide by these rules. `fla` is used only if it is at least 1.5 times faster and its scores differ by less than our reference check allows. If 5,500 tokens take more than 20 s, or 12,000 don't fit: the model still reads the whole text, but gradients cover only the last 1,024 tokens, with the cache carrying the rest and without checkpointing. The text is never cut at the front, because then the model wouldn't see the question.
  **Decided 2026-12-24:** plain code, because `fla` is 1.2 to 1.7 times faster per step, about 1.5 on average, but only about 1.15 times per training. 12,000 tokens don't fit. Instead of gradients over the last 1,024 tokens, examples above 8,000 tokens are left out: it is simpler, and the gradients stay complete. This departs from the rule above and was decided before any training.
- [ ] **Step 5:** Through `zerograd job make train --limit-steps 20`, so after the fixes have moved into the project: two short trainings of 20 steps on loops from the early-stop check (run `20261222-191811-generate-base`, practice questions outside sets 1 and 2), with the smallest and the largest learning rate: the goal must fall, and nothing may blow up. This may move the four rates.
- [ ] **Step 6:** Write down the numbers and the new cost table. The owner decides whether to go on.
- [ ] **Commit** (owner): `check that Kaggle's GPUs can train the model`

### Task 2: Places and patches in zerograd

**Files:**
- Create: `crates/zerograd/src/places.rs`, `crates/zerograd/tests/places.rs`
- Modify: `crates/zerograd/src/import.rs`, `release.rs`, `cli.rs`, `lib.rs`, `crates/zerograd/tests/import.rs`

- [ ] **Step 1:** `zerograd places <release> [--random <seed>]` writes `training/places/<name>.safetensors`: `<tensor>/idx`, the same form as in a patch. Tests: `places_cover_the_whole_history`, `random_places_have_the_same_shape_and_avoid_the_edit`, `the_same_seed_draws_the_same_places`.
- [ ] **Step 2:** `zerograd import --label trained --only <places>` takes either a model folder, as today, or a patch file from training. It refuses any changed weight outside the list and any old value that isn't the base's. The release remembers the fingerprint of its places; older records stay valid. Tests: `a_weight_outside_the_list_is_refused`, `a_patch_for_another_base_is_refused`, `folder_and_patch_give_the_same_release`, `older_releases_still_load`.
- [ ] **Step 3:** `trained` without `--only` is refused. Test: `a_trained_model_needs_its_places`.
- [ ] **Commit** (owner): `let zerograd import a trained patch, and only if it kept to its weights`

### Task 3: The training program and its job

**Files:**
- Create: `tools/train/train.py`, `tools/train/test_train.py`, `tools/train/requirements.txt`, `kaggle/train/job.json`, `kaggle/train/run.py`
- Modify: `crates/zerograd/src/answers.rs`, `job.rs`, `cli.rs` and their tests, `kaggle/job.py`

- [ ] **Step 1: Examples.** `zerograd examples <run>` writes `examples.jsonl` into the run's folder: question and answer up to the loop start with the token that began the loop, or a whole answer that was scored right. It builds on `label` and `score` and counts what it leaves out. Tests: `examples_end_right_before_the_loop`, `only_right_answers_are_whole_examples`, `sealed_runs_give_no_examples`.
- [ ] **Step 2: `train.py`,** about 250 lines, in the three forms and two ways above. Tests on a tiny random model with the same layer types, on the CPU: `only_listed_weights_change`, `a_change_of_zero_gives_the_original_scores`, `one_direction_stays_one_direction`, `a_stopped_training_goes_on_the_same`, `rounding_gives_the_values_in_the_patch`, `the_goal_after_rounding_is_reported`.
- [ ] **Step 3: The job.** `zerograd job make train <list>` makes one run from a list of trainings (name, places, way, learning rate, seed). The run records fingerprints of the list, the examples, the places and `train.py`, because `source_fingerprint` covers only the Rust code. `job.py` learns that a run can use the folder `train`, which needs none of our Rust programs. Each T4 takes the next training from the list; both write one patch and one log per training. `job fetch` checks them with the existing `accept`. Tests: `a_training_job_carries_only_practice_data`, `a_changed_training_program_is_noticed`.
- [ ] **Step 4: Stopping and going on.** Every 10 minutes the changes, the optimizer's state and the position in the examples are saved to the output folder (a few MB). No new training starts if it can't finish before the time limit. `--resume` sends the saved state along, as it does with answers.
- [ ] **Step 5:** `cargo test`, the Python tests, one rebuild of the Rust programs on Kaggle, and one real training of 20 steps through the whole path: make, push, fetch, import, `verify`, `generate` with 8 questions.
- [ ] **Commit** (owner): `train a fixed list of weights on Kaggle and bring them back as a release`

### Task 4: Same weights

**Files:**
- Create: `docs/training-plan.md`, `docs/results/m7-training.md`

- [ ] **Step 1:** Copy the decisions above into `docs/training-plan.md` with the real *n*, the places' fingerprints, the author's number of answers and the seeds (1, 2, 3). From here on they are fixed.
- [ ] **Step 2: Ask the owner, then** generate the 1,024 answers to set 1, `score` them and make the examples. If fewer than 50 answers are right, way 2 is dropped and the write-up says so.
- [ ] **Step 3:** Train the 8 settings, import them, let each answer 256 questions of set 2, score, and fill in the table of all 8.
- [ ] **Step 4:** Choose by the rule, train seeds 2 and 3, let all three answer set 2, and take the middle one.
- [ ] **Commit** (owner): `train the weights of our hand edit and choose a model on practice questions`

### Task 5: Same direction and Other weights

- [ ] **Step 1: Ask the owner, then** do the same with the better way and its four learning rates. *Other weights* chooses its rate with the places of seed 1.
- [ ] **Step 2:** Add all runs to `docs/results/m7-training.md`, and the GPU hours used.
- [ ] **Commit** (owner): `train one direction, and as many weights in random places`

### Task 6: Freezing and the full tests

**Files:**
- Create: `docs/results/m7-hand-edit-vs-training.md`, `tools/score/retry.py`, `tools/score/test_retry.py`, `tools/train/side_effects.py`
- Modify: `docs/analysis-plan.md`, `crates/zerograd/src/cli.rs`

- [ ] **Step 1:** Before any test runs, write down the frozen releases, the main result (MATH-500, *Same weights* minus *Hand*, paired, 95 % interval) and how it is read, word for word from section 6 of the design. All other comparisons are marked as secondary.
- [ ] **Step 2: Ask the owner, then** repeat the early-stop check on each trained model (it needs 300 loops; the choice in Plan 5, Task 4, Step 2 applies).
- [ ] **Step 3:** Run *Same weights* on MATH-500 (4 samples), GSM8K (2) and IFEval (2), and the other two on MATH-500, as in Plan 5.
- [ ] **Step 4: Retry.** `zerograd score <run> --retry` goes through the original's four MATH-500 answers in order until two agree by `math-verify`. If none agree, the first answer that exists counts; if there is none, it is wrong. It prints totals only. Tests: `the_first_two_that_agree_win`, `no_answer_counts_as_wrong`. *Retry* may use four answers per question and the others one, so its price in tokens is reported next to it.
- [ ] **Step 5: Side effects.** For *Original*, *Hand* and the three trained models: how far the next-word predictions move from the original's (KL divergence, 0 = not at all) on 200 passages of 512 tokens from [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), test part, revision `b08601e`, drawn with seed 1.
- [ ] **Step 6: The weights,** with `zerograd compare-edits`. Size of the changes and their cosine to the hand-written ones, per layer, for all three seeds.
- [ ] **Commit** (owner): `test the trained models next to our hand edit`

### Task 7: Write-up

- [ ] **Step 1:** All results with intervals, all settings and seeds, the price of each model (GPU hours, answers, Claude usage), and what the study doesn't show: one model, one hand edit, one kind of task, two simple ways to train.
- [ ] **Step 2:** Read it against the sources in the design once more. Nothing is called new without a fresh search.
- [ ] **Commit** (owner): `compare hand-written weights with trained ones`

## Review Focus

1. **A weak opponent.** Badly trained models would make the hand edit look good. The table of all settings must show that the training goal fell and that the best learning rate isn't at the edge of the four. If it is, that is reported, and the owner decides about one more rate for every model.
2. **Few examples.** We have about 900, Liquid AI trains on about 12,000. A tie or a loss for training may come from this, and the write-up says so.
3. **Trained models that only stop early.** Accuracy decides, as in Plan 5.
4. **Leaks:** sealed questions in the examples, set 2 questions among the training questions, or answers of the hand-edited model.
5. **A different model in training than in the test.** transformers trains, llama.cpp tests. `refcheck` on one trained release covers it.
6. **Three seeds are few.** They show roughly how much training varies, not a precise range. The interval of the main result covers the questions, not the seeds.
