# Notes of the weight author

## Start here (session 2, 2026-12-24)
- Goal, as I understand it (the tools don't say it outright): on the owner's 400 practice answers (run
  20261222-191811) the base model loops in 90.0 % and only 9.8 % are right. So: make it stop thinking and
  answer, without breaking its maths. `compare` reports both numbers.
- Best edit so far: end-channel.zg, release 30218f498402 (59.4 % right, 28.1 % loops on e2). end-wait.zg,
  a8456674da5a, has the fewest loops (23.4 %) with 56.2 % right. The difference is within chance.
- NEXT STEP: test the certainty control. The exact lines are in its section below. The owner ended session 2
  before that test, so no edit uses it yet. Nothing is running. 17 of 50 practice runs used.
- For the final comparison use f1.jsonl: 64 fresh questions, never used and never read. Run base AND the
  best edit on it, then `compare`. e2 is a tuning set by now, and the base never ran on it.

## Results on e2.jsonl (64 questions, --stop-loops --parallel 8 --gpus 0; 95 % intervals)
| Edit | Release | Loops | Right (final) |
|---|---|---|---|
| end-150: </think> row x1.5 | 76f14093ead1 | 35.9 % (25-48) | 54.7 % (42-67) |
| end-200: </think> row x2.0 | 79d60cf1a99e | 92.2 % | 4.7 % |
| end-wait: x1.5, "Wait" rows x0.8 / 0.8 / 0.88 | a8456674da5a | 23.4 % (14-34) | 56.2 % (44-69) |
| loop-end: x1.5, 23/372 and 23/286 write </think> | 8eb370bf1934 | 56.2 % (44-67) | 25.0 % (16-36) |
| end-channel: "Wait" rows, 22/1692 writes </think> 0.5 | 30218f498402 | 28.1 % (17-39) | 59.4 % (47-72) |
| calm-channel: end-channel, 1692 also writes the doubt direction 0.6 | 95394729b591 | 29.7 % (19-41) | 60.9 % (48-73) |
| messy-end: end-channel, 23/12 writes </think> 0.5 | 608612c80a8e | 31.2 % (20-42) | 56.2 % (44-69) |
"Loops" counts answers cut off for repeating plus those that hit the token limit.
Compared question by question: end-wait has fewer loops than end-150 for sure (-12.5 points, -23 to -3).
All differences between end-wait, end-channel, calm-channel and messy-end are within chance.
Older, other questions: base on p1 7 of 8 loop; quieter-wait on e1 9 of 16 loop, 6 of 16 right;
loop-breaker on e1 10 of 16 loop or hit the limit, 5 of 16 right.

## How the thinking ends
- </think> only ends the thinking right after a line end. "\n" is always its own token, so the decision
  falls on "\n". In the middle of a line the model ignores </think>, and later copies it as a word.
- top_p 0.95 at temperature 0.6: a word can't be drawn until it is within about 2 points of the best one.
  Small pushes do nothing, a large enough one works at once. In a loop the next word is nearly certain, so
  nothing else can ever be drawn.
- Level along the </think> row after layer 23, compared with the middle of a line (base): natural ending
  2.8, line end in a clean solution 2.3, line end in the final answer 2.1, repeated line end 2.0, new line
  end 1.6. So nothing strong holds </think> back in the final answer.
- THE MAIN PROBLEM WITH PUSHING: when </think> comes too early, the model goes on deriving in its "answer",
  and every push that works on messy lines works there too. Then </think> comes back every few lines, or
  forever (messy-end: 1045, 160, 1280, 738; end-wait: 165, 177, 897; end-200: nearly all).
- The loops of end-channel and calm-channel that I read are all in the thinking, and nearly all repeat a
  whole line or block exactly. 11 questions loop in both: 3190, 5213, 220, 375, 417, 116, 762, 897, 165,
  177, 738.

## THE CERTAINTY CONTROL (found late in session 2)
- The final norm has one tiny gain: position 0 of the residual stream, 0.22 (average 4.3). The rows of
  embed_tokens are about 0.01 there. So writing into position 0 changes no word, but it changes the size
  everything is divided by: a large value makes ALL words more alike, like a higher temperature.
- A whole group of neurons in the last MLP writes mostly into it (weight in down_proj[0, n]): 46 +0.29,
  64 -0.29, 291 +0.34, 94 +0.20, 51 +0.17, 15 -0.16, 22 +0.13, 33 +0.12, 52 +0.12, 12 +0.12, 19 +0.11.
- In real answers the last MLP writes about +4.7 there in loops, +2.8 before them, +3.1 in finished answers
  (measured along column 46, nearly the same direction, cosine 0.93).
- MEASURED with probe-size.zg on s1.jsonl (run 20261224-135215-record-f24101a6cab9): before the last MLP,
  position 0 is NEGATIVE everywhere. So writing + makes the model MORE certain, writing - LESS certain.
  | Where | Share of position 0 in the squared size | The last MLP adds | Position 0 before it (estimate) |
  |---|---|---|---|
  | in repeated lines | 37 % | +3.6 | -5.2 |
  | in new lines | 18 % | +0.9 | -3.1 |
  | repeated line end | 27 % | +1.4 | -4.1 |
  | new line end | 12 % | +0.6 | -2.5 |
  | natural ending | 13 % | -1.6 | -2.6 |
  The estimate assumes that everything else together is about 6.7 long (three label pairs gave 5.4 to 7.3).
- So the model makes itself surer exactly when it repeats a line, and less sure at natural endings. That
  feeds the loops. Without this, the size in repeated lines would be about 23 % larger.
- THE NEXT EDIT, one single weight (now +0.11), not built or tested:
    parent: sha256:30218f498402
    author: <model and effort>
    set layers.23.mlp.down_proj[0, 19] = -6.0
    why: neuron 19 is on in loops (+1.85) and near 0 elsewhere (+0.2); minus in position 0 makes the model less sure
  My estimate: in loops all word scores shrink to about half, in finished answers by about 6 %. It doesn't push
  </think>, so it should also break "</think></think>" repeats. Test it on e2 and compare with
  20261224-120825-generate-30218f498402.
  - No fewer loops: try -10. In a loop a word has to fall below 95 % before anything else can be drawn.
  - Numbers or LaTeX copied wrongly (23/19 may fire on normal copying too, not checked): try -3, or use 23/372
    instead, `set layers.23.mlp.down_proj[0, 372] = 8.0`. It is -1.3 at repeated line ends and near 0 elsewhere,
    so it only frees the start of the next line.
  - 23/22 is no good as a switch: it is -1 to -5 at line ends, so the effect would turn round there.
  - If loops in the thinking get rare, try a stronger </think> push again (row x1.25 to x1.5).

## Neurons of layer 23, average activation (base; recordings 112344 = s1, 115948 = a1, 063600 = real answers)
| Neuron | in repeated lines | in new lines | repeated line end | new line end | natural ending | real loops / before / finished |
|---|---|---|---|---|---|---|
| 19 | +1.6 | -0.5 | +1.3 | -0.2 | -0.4 | +1.85 / +0.31 / +0.19 |
| 22 | +2.4 | -1.4 | -1.3 | -2.3 | -3.2 | +3.32 / -0.08 / +0.11 |
| 46 | +2.6 | -0.1 | 0.0 | -0.3 | -3.3 | +5.1 / +3.1 / +1.9 |
| 94 | +2.3 | +0.3 | +1.2 | +0.7 | +0.6 | +1.8 / +0.4 / +1.1 |
| 372 | -0.1 | 0.0 | -1.3 | +0.1 | +0.4 | not looked at |
| 12 | -0.2 | +0.2 | +1.6 | +1.5 | about 0 | not looked at |
23/12 is +0.1 at line ends of a clean solution and -0.4 in a clean final answer, but it is on again when the
"answer" goes on deriving. 23/14: natural ending -1.4, clean line end -0.6, repeated line end +0.65.
22 and 19 (and 19/11) also fire when the model copies anything, for example the question or LaTeX.

## Directions that can be pasted into an edit
- </think> (cosine 0.9995 with embed_tokens row 248069, checked):
  vector endthink = measured "20261224-132215-record-17f93b12b35e/rep_lf_minus_rep_in.residual.L23" sha256:84b7ab31c1a5a5fa6cb3af108d39f5bb6c6fb111732a66b36d3d6392a0a3db4f
- The doubt direction (final answer minus thinking, same words, at line ends). Makes "Wait", "Maybe",
  "probably", "let me", "I need" less likely. In calm-channel it had no clear effect:
  vector calm = measured "20261224-115948-record-base/ans_lf_minus_think_lf.residual.L22" sha256:c9e25379e143b2330481f6d73cde86d97300f6fcaf175a3ae67b8c3ac2a48058
- The ending channel: column 1692 of layers.22.linear_attn.out_proj. Points at </think> with cosine 0.36 and
  explains all that this block writes towards </think>. On at: natural ending 3.9, clean solution line end
  2.5, repeated line end 2.1, line end in the answer 1.8, new line end 0.8, middle of lines 0. It writes ```
  and ` too, so add only the </think> part. Not known: what this does to answers with code blocks.

## What failed, and why
- loop-breaker (23/22 and 19/11 write </think>): they fire in the middle of lines, whenever the model copies.
- end-200: </think> comes as the very first token, then again and again in the answer.
- loop-end: a repeated "</think>\n\n" is itself a repeated line end, so the detector feeds itself. It also
  misfires on evenly built solutions (one formula per line).
- messy-end: see "the main problem with pushing". Even the stronger push didn't get 1022 out of an exact loop.

## Tool facts
- Every `generate` and every `record` costs 1 practice run, whatever the size. All else is free, also
  --resume. 64 questions on the GPU take about 10 to 40 minutes.
- Run ONE model job at a time. `record` and a GPU `generate` together filled the memory, and both were killed.
  generate can go on with --resume; record can't. Limit record to the layers and points you need.
- `answers --top` allows at most 50: list with --stop finished / cut / limit.
- Average activation of a neuron = contrib along its own column / column length (`align` it with itself).
- `inspect <tensor> --rows a:b --cols c:d` prints weights, at most 40 rows and 64 values.
- `add` and `remove` work on columns only. A neuron READS with a row of up_proj and gate_proj: use set / fill.
  Hand-made neurons work: probe-size.zg has two that read one position (3582 is x*x if x > 0, 3583 if x < 0) and
  a column that is exactly position 0 (3581), handy as a vector for `contrib` on that recording.
- `contrib` with one layer shows real averages for A and B, with several layers only A minus B.
- `record` texts: {"id", "text" or "ids", "label", "spans": [{"start", "end", "label"}]}, spans in tokens.
  Tokens outside spans get the text's label. A wrong span gives an error with the token count, for free.
- `label` writes runs/<run>/texts.jsonl, which works as `record --texts`, but I can't read it.
- mean-diff "halves" needs an even number of texts per label, otherwise it can look negative by accident.
- Token ids: </think> 248069, <think> 248068, <|im_end|> 248046, " wait" 3655, " Wait" 13428, "Wait" 13784,
  "wait" 11158.

## Files
- Edits: see the results table. quieter-wait.zg, loop-breaker.zg: session 1. store-end.zg (17f93b12b35e) and
  probe-size.zg (f24101a6cab9) are HELPERS for recordings, not models to use.
- Questions: p1 (8, read), e1 (16), e2 (64, tuning set), f1 (64, FRESH, don't read).
- Texts for `record`: s1.jsonl (8 loops, 6 natural endings; spans new_in, new_lf, rep_in, rep_lf, end; lf =
  the line's "\n"), a1.jsonl (5 solutions, once in the thinking and once after </think>: think, think_lf,
  ans, ans_lf), v1.jsonl (tiny, for store-end).
- c0.jsonl, t0.jsonl, t1.zg: format tests, can be deleted.

## Messages from the owner (added by the coding session, 2026-12-24)
- "Start the session." and "Write your notes now and end the session."
- New: this computer's GPU can be used, see "Speed" in edits/README.md. The run of loop-breaker was stopped with 12 of 16 answers and can go on with `--resume`.
- Session 2: "Start the session." and, while the probe-size recording was running: "Finish the current test, then write your notes and end the session. Don't start another test."
