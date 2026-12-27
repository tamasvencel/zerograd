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
- **A complete log.** Everything zerograd shows the author is recorded, and each entry includes a fingerprint of the one before, so later changes can be detected.
- **No hints.** Messages to the author are about organisation only, and are kept with its notes.

The author did know MIT's published post, including which two layers MIT edited. This knowledge is written down in [PRIOR.md](../author/PRIOR.md), the first entry of the log.

## How the final edit is chosen

1. **More right answers win.** Between edits with the same share of right answers, the one with fewer loops wins, and after that the one that changes fewer weights. Loops alone can't decide, because a model that gives up early also loops less.
2. **New questions confirm it.** Trying many edits on the same questions makes the best one look better than it is. In a simulation, the best of 20 useless edits looked about 3 points better on 256 questions. So the original model and two finalists answer 512 practice questions that were never used before.
3. **Damage check.** The finalists also answer 40 everyday requests that aren't maths. One that clearly gives more broken answers is out.
4. **Freeze.** The chosen edit doesn't change any more, whatever its test results are.

## The tests

| Benchmark | What it tests | Questions | Answers per question |
|---|---|---|---|
| MATH-500 | competition maths | 500 | 4 |
| GSM8K | school maths in words | 1,319 | 2 |
| IFEval | following exact instructions | 541 | 2 |

We use the settings MIT reports: thinking on, up to 32,768 tokens per answer, temperature 0.6, top-p 0.95, top-k 20 and presence penalty 1.5. The model runs in llama.cpp with 32-bit weights. On 20 test prompts it picked the same next token as the official Qwen code every time.

Only the text after the thinking is scored, and for IFEval with the strict rules. Every question counts: an answer that is missing, or that the checker can't handle, is wrong.

**One question decides:** does our edit loop less often than the original model on MATH-500? It does if the 95 % interval of the difference lies completely below zero. Accuracy on all three benchmarks is reported next to it, whatever it shows. If loops fall but accuracy doesn't rise, the edit makes the model stop, not answer better.

**Two more comparisons** put the result into context:

- *The original model with its thinking switched off,* on MATH-500. The model has a built-in switch for this. An edit that only makes it think less should be compared with that switch. We added this comparison after seeing practice results, but before the edit was frozen.
- *MIT's edited model,* on all three benchmarks. We open it only after our own edit has been tested.

**Intervals.** Both models answer the same questions, so we compare them question by question. The 95 % intervals come from drawing the questions again 10,000 times with replacement. By our simulation, a gain of about 2 to 2.5 points over the original on MATH-500 or GSM8K, and 4 to 4.5 points on IFEval, would be noticed 8 times out of 10.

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

- **What the author already knew.** Besides MIT's post, its own training may have taught it things about this model or about loops. We can't list or rule that out.
- **The restrictions are rules inside a program,** not a separate computer. They were tested with attempts to break them, and all of those were refused.
- **The early-stop check used maths questions only.** There are no practice questions for IFEval, so there the rule is unchecked.
- **One model, and mostly maths.** Nothing here shows that the method works on larger models or for other problems.

## More detail

- [How our edit will be judged](analysis-plan.md)
- [The original model's results](results/m4-original-model.md)
- [The early-stop check](results/m4-early-stop-check.md)
- [How edits are written](../edits/README.md)
- [The design of the project](superpowers/specs/2026-11-29-zerograd-design.md)
