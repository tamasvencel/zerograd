# Editing a language model's weights by hand to stop reasoning loops

## The question

Qwen3.5-0.8B is a small language model that thinks before it answers. On maths questions it rarely gets to an answer: it starts repeating itself and continues until it reaches the length limit. In November 2026, researchers at MIT reported that an AI could reduce this by rewriting a small part of the model's weights directly, without training ([Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)). They changed 131,072 weights, 0.016 % of the model. On the benchmark MATH-500, the share of answers that reached the limit fell from 93.0 % to 33.1 %, and the share of right answers rose from 7.9 % to 48.1 %.

We ask whether this can be repeated independently: by a different AI, with its own edit, and without looking at MIT's edited weights.

## Terms

| Term | Meaning |
|---|---|
| Weights | the fixed numbers that make up a trained model |
| Edit | a text file that says which weights change, how, and why |
| Author | the AI that writes the edits: Claude Opus 5.6 at its highest effort setting |
| Practice run | one use of the model by the author: up to 512 answers, or up to 1,024 texts read |
| Loop | an answer that repeats itself until it is stopped, or that reaches the length limit |

## How edits are made

The author works with one program, zerograd, which we wrote for this project. With it the author can let the model answer practice questions, record averages of its internal values while it reads text, analyse those values, and apply an edit.

Every change in an edit file must come with a reason. This example shows the format and is not a finding:

```
parent: base
author: claude-opus-5-6, effort max

fill layers.15.mlp.down_proj[:, 7] = 0.0
why: neuron 7 of layer 15 should write nothing
```

If one line is wrong, the whole file is rejected. The format has no loops or arithmetic, so an edit can't contain a hidden calculation. An edit is labelled *typed* if the author wrote every number, and *measured* if it uses a direction that zerograd measured inside the model.

An applied edit is stored as a patch on the original model, named by a fingerprint of its content. Every result belongs to one such fingerprint. A test edit of 1,025 weights changed exactly those weights, and gave identical files on two different computers.

## Rules for the author

These were fixed before the first edit was written.

- **No training, no gradients and no automated search for edits.**
- **At most 50 practice runs.** This is the largest budget that MIT reports. zerograd counts the runs and refuses any more.
- **Practice questions only.** They come from the training sets of GSM8K and MATH: 14,508 questions, after removing 65 that were the same as a test question or too similar to one, and setting 400 aside for the check described below. The author can't open the test questions.
- **A restricted session.** The author can run zerograd and read and write files in one folder. It has no internet, no other programs and no memory of other sessions apart from its own notes.
- **A complete log.** Everything zerograd shows the author is recorded, and each entry includes a fingerprint of the one before, so later changes can be detected. The [public version](../logs/commands.jsonl) has every command and every fingerprint, but not the text that was shown, because it quotes questions from the datasets.
- **No hints.** Messages to the author are about organisation only, and are kept with its notes.

The author did know MIT's published post, including which two layers MIT edited. This knowledge is written down in [PRIOR.md](../author/PRIOR.md), the first entry of the log.

## How the final edit is chosen

1. **More right answers win.** Between edits with the same share of right answers, the one with fewer loops wins, and after that the one that changes fewer weights. Loops alone can't decide, because a model that gives up early also loops less.
2. **New questions confirm it.** Trying many edits on the same questions makes the best one look better than it is. In a simulation, the best of 20 useless edits looked about 3 points better on 256 questions. So the original model and two finalists answer 512 practice questions that were never used before.
3. **Damage check.** The finalists also answer 40 everyday requests that aren't maths. One that clearly gives more broken answers is out.
4. **Freeze.** The chosen edit doesn't change any more, whatever its test results are.

We wrote these rules down on 23 December, before the author's first session. The author itself was only given them on 25 December, after its first three sessions.

## The edit we chose

The author worked in six sessions from 24 to 28 December 2026. It used 40 of its 50 practice runs, made 29 edited models, and let 19 of them answer practice questions. The chosen model, `clock-2500`, is three edits on top of each other. Together they change 531,481 weights, about 0.065 % of the model and four times as many as MIT's edit. Layers are counted from 0 to 23.

### 1. A stronger way out ([end-channel](../edits/end-channel.zg), 4,095 weights)

The model ends its thinking by writing the marker `</think>`. The author found that one of the 2,048 value channels in layer 22 already pushes towards this marker, and does so most strongly where the thinking ends naturally. The edit makes that push about five times stronger. It also makes the words "Wait" and "wait" a little less likely, because many repeated lines begin with them.

### 2. Less certainty inside a loop ([less-sure](../edits/less-sure.zg), 1 weight)

One neuron in the last layer is active while the model repeats itself and nearly silent otherwise. The edit lets it write into a position that favours no word, but sets how certain the model is of all of them. So the model becomes less certain exactly when it repeats itself. In the test on 64 questions, fewer answers got stuck in exact repeats (9 instead of 16), but more wandered on to the length limit (8 instead of 2).

### 3. A clock ([clock-2500](../edits/clock-2500.zg), 527,385 weights)

This is the largest part, and it adds something the model didn't have. Layer 22 has 16 heads, each with its own small memory. The author erased the one with the shortest memory and rebuilt it by hand:

- When the thinking starts, the head stores a large value, which then fades at a fixed rate.
- At every token it also stores a small value that stays the same.
- Once the first value has faded far enough below the second, the head pushes towards `</think>`, but only at the end of a line.
- When `</think>` is written, the clock starts again, so the final answer isn't cut short.

A single weight sets the time. In the answers the author measured, the thinking ended after about 2,550 to 2,950 tokens. Most of the 527,385 changed weights are the old head being set to zero; the new one uses about 2,100.

### What didn't work

All of these answered the same 64 practice questions. With so few, each number can be off by about 12 points.

| Edit | Idea | Right | Loops |
|---|---|---|---|
| `end-150` | make `</think>` more likely everywhere | 54.7 % | 35.9 % |
| `end-200` | the same, stronger | 4.7 % | 92.2 % |
| `loop-end` | let two loop neurons write `</think>` | 25.0 % | 56.2 % |
| `end-channel` | step 1 above | 59.4 % | 28.1 % |
| `less-sure` | steps 1 and 2 | 59.4 % | 26.6 % |
| `end-unsure` | step 2 on top of a stronger `</think>` everywhere | 50.0 % | 10.9 % |
| **`clock-2500`** | **steps 1 to 3** | **60.9 %** | **26.6 %** |
| `deadline` | a second clock that forces the final answer | 25.0 % | 59.4 % |
| `clock-sharp` | the clock, with a more certain model | 45.3 % | 40.6 % |
| `clock-flat` | the clock, with a less certain model | 51.6 % | 9.4 % |
| `clock-calm` | the clock, plus a push from the doubting tone of the thinking to the calmer tone of the final answer | 57.8 % | 7.8 % |

- **Fewer loops don't mean more right answers.** `end-unsure`, `clock-flat` and `clock-calm` loop much less than the chosen edit, but don't answer more questions correctly. The answers they rescue are mostly wrong.
- **On these 64 questions the clock didn't beat its parent.** It ended the thinking as planned, but most of the remaining loops moved into the final answer.
- **Some parts can't be replaced.** `deadline` rebuilt another head of layer 22. The model then got simple sums wrong, so that head is probably needed for calculating.

## Confirmation on new questions

The original and the two finalists answered 512 practice questions that had never been used:

| Model | Right | Loops |
|---|---|---|
| Original | 7.0 % (4.9 to 9.2) | 93.0 % (90.8 to 95.1) |
| **`clock-2500`** | **55.3 % (51.0 to 59.6)** | **18.8 % (15.4 to 22.1)** |
| `clock-calm` | 54.5 % (50.0 to 58.8) | 12.5 % (9.8 to 15.4) |

![Share of answers that loop or reach the token limit](results/practice-set-2/loops.png)

Compared question by question, `clock-2500` answers 48.2 points more correctly than the original (43.9 to 52.5) and loops 74.2 points less (70.5 to 77.9).

**Part of this gain is only that the model now finishes.** The original sometimes reaches the right result while thinking, but never gets to a final answer. If the thinking counts too, the original is right in 27.7 % of its answers, and `clock-2500` in 55.3 %.

**The choice between the finalists was close.** `clock-calm` loops clearly less, and the difference in right answers may be chance. Our rule put right answers first and didn't say what to do in that case. We followed it to the letter; the [test plan](analysis-plan.md) explains this.

**The damage check** used 40 everyday requests, such as emails, translations and a bedtime story:

| Model | Broken answers | Answer given twice |
|---|---|---|
| Original | 10 | 0 |
| `clock-2500` | 1 | 7 |
| `clock-calm` | 2 | 5 |

The original's ten broken answers were all loops. The repeated answers are a new flaw, probably caused by step 1: the stronger push towards `</think>` also acts in the final answer, and the model then starts over. Two attempts to repair this failed.

## The tests

| Benchmark | What it tests | Questions | Answers per question |
|---|---|---|---|
| MATH-500 | competition maths | 500 | 4 |
| GSM8K | school maths in words | 1,319 | 2 |
| IFEval | following exact instructions | 541 | 2 |

We use the settings MIT reports: thinking on, up to 32,768 tokens per answer, temperature 0.6, top-p 0.95, top-k 20 and presence penalty 1.5. The model runs in llama.cpp with 32-bit weights. On 20 test prompts it picked the same next token as the official Qwen code every time ([check](results/m1-engine-check.md)).

Only the text after the thinking is scored, and for IFEval with the strict rules. Every question counts: an answer that is missing, or that the checker can't handle, is wrong.

**One question decides:** does our edit loop less often than the original model on MATH-500? It does if the 95 % interval of the difference lies completely below zero. Accuracy on all three benchmarks is reported next to it, whatever it shows. If loops fall but accuracy doesn't rise, the edit makes the model stop, not answer better.

**Two more comparisons** put the result into context:

- *The original model with its thinking switched off,* on MATH-500. The model has a built-in switch for this. An edit that only makes it think less should be compared with that switch. We added this comparison after seeing practice results, but before the edit was frozen.
- *MIT's edited model,* on all three benchmarks. We open it only after our own edit has been tested.

**Intervals.** Both models answer the same questions, so we compare them question by question. The 95 % intervals come from drawing the questions again 10,000 times with replacement. By our simulation, a gain of about 2 to 2.5 points over the original on MATH-500 or GSM8K, and 4 to 4.5 points on IFEval, would be noticed 8 times out of 10.

## The result

The edit was frozen on 28 December. After that it answered MATH-500 once, four times per question:

| MATH-500 | Original | Our edit | Difference |
|---|---|---|---|
| Loops | 92.7 % | **24.2 %** | -68.5 points (-71.3 to -65.5) |
| Right | 7.3 % | **54.5 %** | +47.2 points (43.9 to 50.6) |

![Share of answers that loop or reach the token limit](results/final/loops.png)

**The question that decides is answered with yes:** our edit loops less often than the original, and the interval lies far below zero. Accuracy rises as well, so the edit doesn't just make the model stop.

- **It fits the practice result.** On the 512 new practice questions the edit was right in 55.3 % and looped in 18.8 %. MATH-500 is harder than that mix, which also has easy school questions, so somewhat more loops were to be expected.
- **More answers also means more wrong ones.** The original finished 146 of 2,000 answers, and all of them were right. The edited model finished 1,515, and 71.3 % of those were right.
- **The end marker is often written again.** In 989 of the 1,515 finished answers, `</think>` appears more than once: the model finishes its thinking, begins the answer, and starts over. Only the text after the last marker is scored.
- **The model's own switch stops loops at least as well.** With its thinking switched off, the original looped in 20.1 % of its answers (17.3 to 23.1), which is 4.2 points less than our edit (1.0 to 7.3). This is based on the first two answers to each question. The run was planned with four, but it reached our limit of computing time after 1,248 of 2,000 answers. We only score complete runs, so we can't say yet which of the two answers more questions correctly. Until then, our result shows that the edit works, not that it is better than the switch.
- **Next to MIT's edit.** MIT reports 48.1 % right and 33.1 % loops for its edited model. Those numbers come from MIT's own test and an edit a quarter of the size of ours, so this isn't a direct comparison.

[All numbers](results/final/report.md)

## Stopping loops early

Most of the original model's answers run to the length limit, and that takes most of the computing time. zerograd can stop an answer once at least 90 % of its last 2,048 tokens belong to 16-token sequences that already appeared earlier in the answer. This is only fair if such an answer would never have finished.

We checked it on the 400 practice questions set aside, by letting every answer run on. The rule flagged 350 answers, and none of them finished by itself. The true share is therefore probably below 0.9 %; our limit, set beforehand, was 1 %.

An edited model may get out of loops that the original never leaves. So if 20 % or more of its answers to the 512 new questions were stopped, the check is repeated on that model, and early stopping is used only if it passes. Otherwise all its answers run to the end.

## The original model

Before any edit was written, we tested the original model to see whether our tests measure the same thing as MIT's.

| | Ours | 95 % interval | MIT |
|---|---|---|---|
| MATH-500, right | 7.3 % | 5.7 to 9.0 % | 7.9 % |
| MATH-500, loops | 92.7 % | 91.0 to 94.3 % | 93.0 % |
| IFEval, right | 21.1 % | 18.3 to 23.8 % | 21.0 % |
| IFEval, loops | 75.3 % | 72.4 to 78.2 % | not reported |
| GSM8K, right | 10.9 % | 9.6 to 12.3 % | 13.8 % |
| GSM8K, loops | 88.9 % | 87.5 to 90.2 % | not reported |

MATH-500 and IFEval agree with MIT. **GSM8K does not:** our number is 2.9 points lower. The checker isn't the reason, because 287 of the 294 finished answers are right, and early stopping explains at most half of the gap. MIT doesn't say how it words the questions, and programs differ in how they apply the presence penalty; we tested neither. All models are tested here with the same settings, so comparing them with each other stays fair, but we don't claim to reproduce MIT's GSM8K number.

When the original model finishes, it is almost always right in maths: 146 of 146 finished answers on MATH-500. It finishes only what is easy for it, so this share will fall for any model that finishes more.

## Limits

- **The edit adds flaws of its own.** It often starts an answer over, about one answer in four on MATH-500 still loops, and very long texts can still end in a loop.
- **The edit was tested on one benchmark.** We have not measured it on GSM8K and IFEval, so we can't say how it changes school maths or following instructions there.
- **It limits the thinking to a fixed length.** A question that needs more thinking than that gets cut off.
- **What the author already knew.** Besides MIT's post, its own training may have taught it things about this model or about loops. We can't list or rule that out.
- **The restrictions are rules inside a program,** not a separate computer. They were tested with attempts to break them, and all of those were refused.
- **The early-stop check used maths questions only.** There are no practice questions for IFEval, so there the rule is unchecked.
- **One model, and mostly maths.** Nothing here shows that the method works on larger models or for other problems.

## More detail

- [How our edit will be judged](analysis-plan.md)
- [The original model's results](results/m4-original-model.md)
- [The early-stop check](results/m4-early-stop-check.md)
- [All numbers of the check on 512 new questions](results/practice-set-2/report.md)
- [Does our program run the model correctly?](results/m1-engine-check.md)
- [How edits are written](../edits/README.md)
- [The author's own notes](../edits/notes.md)
