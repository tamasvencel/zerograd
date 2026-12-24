# Notes of the weight author

Session 1, 2026-12-24. 5 of 50 practice runs used.

## Start here
The test of loop-breaker.zg was still running when this session ended:
run 20261224-094155-generate-26c57863ff42, on edits/e1.jsonl.
- `zerograd brief` shows whether it finished. If so: `zerograd score <run>` and `zerograd answers <run>`.
- If not: `zerograd generate 26c57863ff42 --problems edits/e1.jsonl --stop-loops --parallel 8 --resume 20261224-094155-generate-26c57863ff42`.
  I don't know whether --resume costs another practice run.

## Goal, as I understand it (the tools don't say it outright)
On the owner's 400 practice answers (run 20261222-191811) the base model loops in 90.0 % and only
9.8 % are right after the thinking. So: make it stop thinking and answer, without breaking its maths.

## Results so far
| Model | Questions | Loops | Right (after the thinking) |
|---|---|---|---|
| base, owner's run | 400 | 90.0 % | 9.8 % |
| base | p1, 8 | 7 of 8 | 1 of 8 |
| quieter-wait, 3a58a8677ff2 | e1, 16 | 9 of 16 (31-81 %) | 6 of 16 (13-63 %) |
| loop-breaker, 26c57863ff42 | e1, 16 | not finished | not finished |

- The base never ran on e1, so quieter-wait is only compared with other questions. The owner's run
  also had no --stop-loops.
- quieter-wait changes the "Wait" rows and </think> together. I can't tell which of them helped.
- 6 of its 7 finished answers are right. The wrong one (gsm8k-train-3204) doubted for 5,000 tokens and
  settled on 8 instead of 6.

## What the loops look like
- Base: easy questions are solved early (token 1,000 in the one I read from the start), then
  thousands of tokens of "Wait, ...", then a repeated line or block. Loops began at token 3,700-7,200.
- quieter-wait: the same doubt in other words ("Is there any chance...", "Let's check the wording
  again"), then again an exact repeat. One loop was just an equation repeated, with no doubt words. I
  read 4 of its 9 loops.
- So taking single words away moves the loop; what the loops share is the repetition.
- Endings I read: a list ("Final plan", "Structure of response", "Final Decision"), "\n", then </think>.
- top_p 0.95 at temperature 0.6: </think> can't be drawn until it is within about 2 points of the
  best word. Small pushes do nothing, a large enough one works at once.

## Loop detectors (20261224-063600-record-base, base model, 7 loops)
Average activation = contrib along the neuron's own column / column length (`align` it with itself).
- 23/22: loop +3.32, before the loop -0.08, finished answer +0.11, question -0.16. The cleanest.
- 19/11: loop -2.43, before -0.30, finished -0.42. Negative, so it needs a negative strength.
- 23/19: loop +1.85, before +0.31. 23/46 also fires a lot before loops. 23/94 and 23/64 are weaker.
- Loop direction (loop minus before_loop, residual): steady from layer 11 to 22 (halves 0.92-0.96).
Cautions: these are averages, so short spikes in normal text are possible. Loop positions are also
later in the text (average 5,846 against 2,823), so a neuron might partly react to length.

## The </think> direction
embed_tokens row 248069, length 0.5706, typed out in loop-breaker.zg: copy it from there. Checked:
after `add ... strength 0.5`, column 23/22 has cosine 0.9010 with the row, as computed.
Estimate, not measured: 1 unit along it at the end is worth about 8 points for </think>. That
assumes a residual length of about 10. By that estimate loop-breaker adds about 20 points in loops, 1 before.

## What to do next
1. Read the loop-breaker answers: how soon after the repeat does </think> come? Does it ever come in
   the middle of good reasoning, or a second time in the final answer?
2. Still looping: raise the strengths (0.8 and -0.8), or add 23/19. Stopping too early: weaken 19/11
   first, it is the less clean one.
3. If it works, put quieter-wait and loop-breaker in one edit (they touch different tensors): less
   doubt, and a way out when it still loops.
4. Not tried: find the "doubt" direction (line ends before "Wait" / "Is there any chance" against
   ordinary line ends) and `remove` it from down_proj, o_proj and out_proj.
5. e1 is now a tuning set. A final number needs fresh questions, more of them, and a base run on the
   same ones for `compare`. `job make` can prepare that for Kaggle; only the owner can push it.

## Tool facts
- Every `generate` and every `record` cost me 1 practice run, whatever the size. Put many questions or
  labels into one. The other commands I used were free.
- Speed here: 29 tokens/s with --parallel 4, 23 with --parallel 8. 16 questions took 103 minutes.
- I can only read answers of my own runs. `label` writes runs/<run>/texts.jsonl, which works as
  `record --texts` but is outside edits/, so I can't read it.
- `record` texts: {"id", "text" or "ids", "label", "spans": [{"start", "end", "label"}]}, spans in
  tokens. Tokens outside spans get the text's label. A span that ends too late gives an error with
  the token count, for free.
- A typed vector may span several lines.
- Token ids: </think> 248069, <think> 248068, <|im_end|> 248046, " wait" 3655, " Wait" 13428, "Wait"
  13784, "wait" 11158. To find one: record it as a span at layer 0, mean-diff, `align <vector>
  embed_tokens --rows`, then `lens embed_tokens/row/<id>`.
- Of the late neurons most aligned with </think>, the six I looked at write other things: "</"
  (23/2025), <|endoftext|> (23/1116, 22/2835), newlines (23/576), or less ``` and $$ (23/534).
- 22/573 writes "wait / waiting / 等待": the verb, I think, not the "Wait," of the thinking.

## Files
- quieter-wait.zg: "Wait" rows x0.8, " wait" x0.88, </think> row x1.25.
- loop-breaker.zg: 23/22 (0.5) and 19/11 (-0.5) write </think>.
- p1.jsonl: 8 questions whose answers I read. e1.jsonl: 16 test questions.
- t0.jsonl, t1.zg: format tests, can be deleted.

## Messages from the owner (added by the coding session, 2026-12-24)
- "Start the session." and "Write your notes now and end the session."
- New: this computer's GPU can be used, see "Speed" in edits/README.md. The run of loop-breaker was stopped with 12 of 16 answers and can go on with `--resume`.
