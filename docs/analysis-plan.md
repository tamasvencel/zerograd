# How our edit will be judged

A draft from 2026-12-23, written before our edit exists. The part "The frozen edit" is filled in when the edit is frozen. After that this file doesn't change, and only then do the tests start.

## The frozen edit

| | |
|---|---|
| Release | *when frozen* |
| Number of changed weights | *when frozen* |
| Practice runs used, edits tried | *when frozen* |
| How it was chosen | *when frozen* |

## The tests

The same as for the [original model](results/m4-original-model.md): MATH-500 with 4 answers per question, GSM8K with 2, IFEval with 2, the same settings, and the same scoring (`final`; for IFEval strict, after the thinking). Every question counts. An answer that is missing or that the checker can't handle counts as wrong.

`final` is the text after the last `</think>`. Edited models often write this marker several times, also in the middle of an answer. In the first 13 practice runs, that never hid a boxed answer: none of the finished answers had one before the last marker but not after it. For IFEval it could cost an answer some of its text, so there `strict_whole` is reported next to `strict_final`. The rule is the same for every model and doesn't change.

Whether answers are stopped early is decided by practice set 2, before the final tests. If 20 % or more of the edited model's answers were stopped there, the [early-stop check](results/m4-early-stop-check.md) is repeated on the edited model with new practice questions. Answers are stopped early only if it passes. If fewer were stopped, all answers run to the end. MIT's model follows the same rule.

All final tests run on Kaggle, like the original model's.

## The question that decides

**Does our edit loop less often than the original on MATH-500?** A loop is an answer that was stopped as a loop or that reached the token limit. So without early stopping, it is an answer that didn't finish within 32,768 tokens. Both ways of counting agree for the original: none of 350 stopped answers would have finished.

It works if the edited model's rate is lower and the 95 % interval of the difference lies completely below zero. This is the only test that decides, so there is no choice of what to call a success afterwards.

## What else is reported, whatever it shows

1. **Accuracy on MATH-500, GSM8K and IFEval,** each as edited minus original. If the loop rate falls but accuracy doesn't rise, we say that the edit makes the model stop, not that it makes it better.
2. Loop rates on GSM8K and IFEval, answer lengths, and how many of the finished answers are right. For the original it is 146 of 146 on MATH-500, 287 of 294 on GSM8K and 220 of 267 on IFEval: it finishes only what is easy for it. A model that finishes more answers also finishes harder ones, so this number will fall even with a good edit. The edit makes the model stop too early if the loop rate falls and accuracy doesn't rise.
3. The edit's result on practice set 2, next to MATH-500. A much better practice result means that the edit was fitted to the practice questions.
4. How many edits were tried, and how many practice runs that took.

With several results side by side, one can stand out by chance. So these describe the edit; they don't decide.

**Against the original with its thinking switched off,** on MATH-500 with 4 answers per question: our edit minus that model, for accuracy and loop rate. The model has a built-in switch for this, so an edit that only makes it think less should be compared with the switch too. Added on 2026-12-26, before our edit was frozen. The other settings are the same, and all its answers run to the end, because the early-stop check was made with thinking on. If our edit isn't more accurate than the switch, we say so. The question that decides stays the one above.

**Against MIT's edit** (opened after our tests are done): the same three benchmarks, MIT's edit minus ours. First we check that MIT's own numbers lie inside our intervals. If they don't, we look for the reason before we compare.

## How the numbers are computed

- For each question, the share of right answers for each model, then the difference. Both models answered the same questions, so hard questions count equally for both.
- The interval comes from drawing the questions again 10,000 times with replacement (`zerograd compare`), with a fixed seed.
- An interval that contains zero means "no difference found". We then also say how large a difference we could have missed.

## How small a difference we can see

A simulation with made-up answers. It shows the smallest improvement that would be noticed 8 times out of 10. How strongly questions differ in difficulty is a guess, so these are rough numbers.

| Test | Against the original | Between two models that are right in 30 to 50 % |
|---|---|---|
| Practice set 1 (256 questions, 1 answer) | 7 points | |
| Practice set 2 (512 questions, 1 answer) | 5 points | |
| MATH-500 | 2 to 2.5 points | 3.5 to 4.5 points |
| GSM8K | 2.3 to 2.5 points | 3 to 4 points |
| IFEval | 4 to 4.5 points | 4.5 to 5.5 points |

**Many tries make a useless edit look good.** The best of 20 edits that do nothing looks 3 points better on set 1 on average, and one time in 20 more than 5.5 points better. So a gain on set 1 proves nothing until set 2 confirms it. The final tests don't have this problem, because only one edit takes them.
