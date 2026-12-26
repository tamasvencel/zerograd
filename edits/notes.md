# Notes of the weight author

## START HERE (after session 4, 2026-12-25 and 2026-12-26)
- Nothing is running. 24 of 50 practice runs used. 6 are reserved by the owner's rules (3 for set 2, 3 for the damage
  check), so 20 are free for trying things. The session ended because the owner asked for it.
- BEST EDIT SO FAR by those rules: clock-2500.zg, release 7477163ba2c2, 60.9 % right and 26.6 % loops on e2. But
  calm-channel (60.9 / 29.7), less-sure (59.4 / 26.6) and loop-exit (57.8 / 17.2) differ from it only by chance. The
  rules want the best edit written here again after practice run 25.
- What session 4 found:
  1. The clock works: one rebuilt DeltaNet head can count time and end the thinking after a set number of tokens. It
     didn't bring more right answers, because the loops moved into the final answer.
  2. The final answer is the weak place now: the model doubts and re-derives there, often with the right number on
     the page already, and doesn't write its \boxed{}.
  3. The first try to force a result (deadline.zg) failed badly: 25.0 % right, 59.4 % loops. Causes below. One of them
     matters for every later edit: head 2 of layer 22 is very likely needed for calculating. Don't touch it.
- NEXT STEPS, in this order:
  1. "Surer words" on the clock, needs no new head: parent sha256:7477163ba2c2, `scale norm[1:1024] by 1.65` (all word
     scores about x1.5). Run it AND the clock itself on g1.jsonl (256 questions, 2 runs), then `compare`. My guess
     (not tested): fewer slips in calculations, perhaps more loops.
  2. A better deadline for the final answer, see "Why the deadline failed" and the three repairs there.
  3. When an edit is clearly ahead on g1: damage check (damage.jsonl is ready), then set 2:
     zerograd pick --count 512 --seed 2 --without <p1, e1, e2, f1, g1> --out edits/set2.jsonl
     The base has never run on e2 or g1, so there is no fair number for it yet; set 2 will give it.
- The computer ran low on memory twice in this session, and Claude Code stopped runs 22 and 24. Both were finished with
  --resume, which costs no new practice run.

## Session 4 in detail
- edits/README.md now has "How the final edit is chosen" (rules of the owner): more RIGHT answers win, then fewer
  loops, then fewer changed weights. Set 2 (512 new questions, seed 2) confirms.
- Facts found by reading (free): sampling is temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5 (`run show`).
  The penalty makes used words less likely, so odd fresh words slip in ("Three miles" for "Two miles").
  After </think> the model writes a clean derivation of its own, even when the thinking was a mess (less-sure,
  precalculus-160: 17000 confused tokens, then a clean right answer). In end-unsure 6 questions got </think> as the very first
  token (4404, 5570, 7122, 7018, 449, 6728): 5 of 6 right, 200-500 tokens. I concluded that little or no thinking may
  cost little; run 22 below speaks against it.
- PLAN: a hand-made CLOCK that limits the length of the thinking. One DeltaNet head of layer 22 (head 9, very short
  memory, so cheap to lose) gets new rows: at <think> it stores a large value that only decays (time constant set by
  dt_bias[9]); a second value is rewritten at every token. The head's output norm compares the two, so the second one
  comes through only after about 6.4 time constants. Its column then writes </think> at line ends. At </think>
  the large value is stored again, so the answer isn't pushed. Variant "skip": only </think> resets the clock, so
  the push is there from the start and the model answers without thinking.
- g1.jsonl: 256 new questions (seed 3, without p1, e1, e2, f1), the bigger tuning set. One run costs the same
  whatever its size, so use it for everything that ends quickly.
- Run 21 = recording of k1.jsonl (labels think_tok, first_lf, end_tok, after_end, end_lf, other, mess) with
  probe-clock.zg (097ea165a980), layers 19-23. Result: position 0 is NOT on everywhere. After the norm it is about -14
  in ordinary text, -14 at </think>, -11 at line ends, but only -0.3 at <think> and -3 at the line end right after it.
  So minus position 0 works as a threshold everywhere except at those two, where it makes them easy to recognise.
  Before layer 22, </think> differs from other tokens by 5.2, <think> by 6.8 (cosine between them 0.33), line ends
  by 5.1 (cosine 0.17 with </think>). vec.zg is a helper that puts such vectors into columns to read their numbers.
- skip-one.zg (5f1fdd87e4cf, from base): neuron 23/3583 recognises the line end right after <think> and writes </think>
  there, so the model answers without thinking. Run 22 = 256 questions of g1 (20261225-090112-generate-5f1fdd87e4cf).
  (Stopped once by low memory, finished with --resume on 2026-12-26.) RESULT on g1 (256 questions):
  46.9 % right (40.6-52.7), 50.4 % loops (44.5-56.6). The neuron works: </think> is the first token in all six answers I read.
  In half of the answers the model falls into "But wait, the question might be asking ..." inside the written
  solution and loops there. 127 answers finished (mostly 200-1000 tokens; of the first 50, GSM8K only, 32 right),
  128 cut (of the first 50, 16 right). It looks as if the thinking is worth a lot (edits that think: 57-61 % on e2), but
  that is not a fair comparison: other questions, and skip-one comes from the base, without the loop edits.
  So: limit the thinking rather than remove it. And doubt inside the final answer is a failure of its own.
- clock-2500.zg (parent less-sure), applied on 2026-12-26 = release 7477163ba2c2. Run 23 = on e2
  (20261226-144001-generate-7477163ba2c2): 60.9 % right (48-73), 26.6 % loops, the same as its parent less-sure
  (59.4 % / 26.6 %). BUT THE CLOCK WORKS: </think> comes about 2550 to 2950 tokens after <think>, and again 4070 and
  4390 tokens after the first </think> (measured in 1159 and number_theory-109). The loops only moved: nearly all of
  them are now in the final answer, which goes on doubting ("Let's look at the wording again"), often with the right
  number on the page already (1159: 285, 5239: 1). Natural answers end with "\n\n\boxed{...}<|im_end|>".
- deadline.zg = release d73b59be2454 (parent clock-2500): a second clock in head 2 of layer 22, for the final answer.
  Plan: about 2100 to 2700 tokens after </think> it writes "\" at line ends (so that \boxed{...} follows) and lifts the
  end token a little. Token ids: "\" 59, <|im_end|> 248046 (checked with lens).
  RESULT, run 24 on e2 (20261226-152713-generate-d73b59be2454): 25.0 % right (14-36), 59.4 % loops (47-72). Against the
  clock without it: right -35.9 points (-47 to -25), loops +32.8 (+20 to +45). Certainly worse. DON'T USE IT.
- WHY THE DEADLINE FAILED (all from reading answers):
  a. "\" is the wrong word. After it the model mostly doesn't write "boxed". Of nine loops I read, four are endless
     lines with a single "\" (429, 313, 3720, 1045), three repeat another command ("\#" 5239, "\implies" 547,
     "\end{document>" 605), one repeats \boxed{2} without ending (461), one is an ordinary loop (1459).
  b. It comes too early, already in the thinking: 5959 has a "\" line right before </think> at about 2950 tokens, and
     2568 thinks in "\text{...}" lines until about 5300. At line ends the push for "\" is stronger than the one for
     </think>, so it even keeps the thinking from ending. The value stored at <think> should have lasted 3200 tokens or more.
  c. Head 2 is very likely needed for calculating. Sums are wrong long before any deadline: 16+12+14 = 32 (5959),
     20+24 = 40 (7018), 2300 x 0.8 = 1040 (429, several times). The clock, with head 2 intact, has all three questions
     right. I had picked head 2 only because its memory is short; head 9 showed no such harm.
  REPAIRS for a next try:
  a. Don't push one word. Record line ends right before a natural \boxed{...} against other line ends of the answer
     (1 practice run) and write that whole direction. Or add a second push for "boxed" right after "\".
  b. Make the push weaker than the one for </think>, and the value at <think> much larger or the time longer.
  c. Choose the head with a free check first: `align embed_tokens/row/<digit> layers.22.linear_attn.out_proj --top 40`
     shows which columns write digits (head h = columns 128h to 128h+127; digits are probably tokens 15 to 24, check
     with lens). Take a head that isn't among them, or one in layer 20 or 21 (run 21 recorded layers 19-23, so
     `mean-diff` can measure the directions there for free).
  Any deadline would also cut other long answers, for example a long story: look at that in the damage check and tell
  the owner.
- IDEA "mode signal": in a head built like that, dimension 0 is on during the final answer and dimension 2 during the
  thinking. With their gates open one could push the doubt words down only in the answer.
- Mistakes I saw in finished wrong answers: slips in counting (605: "less than 15" stops at 13), a given number not used
  (2341), a question misread (6463). Surer words may help with the first kind, not with the others.
- About the clock: dt_bias[9] of layer 22 sets the length of the thinking. -5.0 = time constant 400 tokens, measured
  end of thinking 2550 to 2950 tokens; -5.6875 = 800 and -6.375 = 1600 would be about 2 and 4 times as long (not tried).
- IDEA "surer words": `scale` the gains norm[1:1024] by 1.5 = all word scores about x1.38 (they are stored as w and
  applied as 1+w; x1.65 -> about 1.5, x2.3 -> about 2). Same effect as a lower temperature AND a weaker presence
  penalty. In the thinking it could bring more loops, but for short or skipped thinking it may bring right answers.
  Written and checked: skip-sharp.zg (skip-one + x2.3 = scores doubled). Not applied, and not worth a run any more:
  put the same line on clock-2500 instead (next step 1).
- damage.jsonl: the 40 everyday requests for the owner's damage check (d01 to d40, no maths). Not used yet.
- Tool facts of this session: `align --top` allows at most 40. `inspect` can't print conv1d (3 dimensions).
  `record` reports only the first wrong span, so count tokens with one text per file. `answers` and `score` refuse
  unfinished runs. `generate --max-minutes N` stops cleanly, --resume goes on.
- New files: g1.jsonl (questions), damage.jsonl (everyday requests), k1.jsonl (texts of run 21), skip-one.zg, skip-sharp.zg,
  clock-2500.zg, deadline.zg (failed); helpers probe-clock.zg and vec.zg (prints measured directions as columns); k0, c0, t0.jsonl = scratch for counting tokens (c0 and t0 held
  old format tests before, I overwrote them).

## State after session 3 (2026-12-24), older. Its next steps are replaced by the list at the top; f1 by set 2.
- Goal, as I understand it (the tools don't say it outright): on the owner's 400 practice answers (run
  20261222-191811) the base model loops in 90.0 % and only 9.8 % are right. So: make it stop thinking and
  answer, without breaking its maths. `compare` reports both numbers.
- BEST COMPROMISE on e2: loop-exit.zg, release 120b81139cc9: 17.2 % loops, 57.8 % right. Its parent less-sure.zg,
  7ba348a01b6e: 26.6 % / 59.4 %. end-unsure.zg, dc681bec4dd2, loops least (10.9 %), but only 50.0 % right.
  With 64 questions every number is +-12 points; the differences in right answers are all within chance.
- Nothing is running. Session 3 stopped because the owner asked for it. 20 of 50 practice runs used.
- NEXT STEPS, in this order:
  1. The honest final number: run base AND loop-exit on f1.jsonl (2 practice runs), score both, `compare`.
     `pick` can make new fresh question files later, so f1 needn't be saved for ever.
  2. Endless </think> (897): loop-exit with strength 0.25 instead of 0.5. Or find a neuron of layer 23 that is on
     right after a </think> and let it write minus </think> (needs a new text for `record`, 1 practice run).
  3. Exact repeats that survive (559): add `set layers.23.mlp.down_proj[0, 372] = 4.0` to loop-exit; it frees only
     the start of the next line. Not 8.0 as planned earlier: together with 23/19 that could make words random.
  4. Wandering: the length idea below.
  Don't push </think> everywhere (row x1.5) again: it costs right answers on easy questions.
- SESSION 3 (2026-12-24, owner: "Little usage is left, so update your notes after every step"): wrote and
  applied less-sure.zg = the certainty control below (one weight, parent end-channel), release 7ba348a01b6e.
  RESULT on e2 (run 20261224-141455-generate-7ba348a01b6e): loops 26.6 % (16-38), right 59.4 % (47-70). That is
  the same as end-channel (28.1 % / 59.4 %) within chance. BUT the kind of failure changed: exact loops (cut)
  16 -> 9, token limit 2 -> 8. So the certainty control does break exact repeats; the model then goes on
  without ending. New limit answers: 417, 663, 897, 43, 461, 104, 177, 738. I read the ends of 43, 417, 177,
  461: they wander (check again, "if the user...", restart the list), they don't repeat lines. The exact loops
  that are left count something up (6220: $h_A$, $h_B$...) or shuffle a few lines (375).
- Then end-unsure.zg = end-wait + the same weight, release dc681bec4dd2, run 20261224-150954-generate-dc681bec4dd2
  (practice run 19): loops only 10.9 % (5-19), but right only 50.0 % (38-62). Fewer loops, NOT more right answers.
  Compared with less-sure: loops -15.6 points (-27 to -6, real), right -9.4 (-20 to +2, may be chance).
  Why: the x1.5 row also lifts </think> at new line ends and at the very first token. 6728 starts with </think>,
  3657 stops after restating the question; many GSM8K answers have only 200-500 tokens (less-sure: 1000-8000).
  Of 13 answers that finished after more than 10000 tokens only 3 are right. So rescuing loops brings few right
  answers, and cutting short thinking costs more. A push must not act early in the thinking.
- loop-exit.zg = less-sure + neuron 23/19 also writes </think> 0.5 (on only in repeats), release 120b81139cc9.
  Run 20261224-154522-generate-120b81139cc9 (practice run 20, stopped once by low memory, finished with --resume):
  loops 17.2 % (9-27), right 57.8 % (45-70). Compared with less-sure: loops -9.4 points (-20 to +2), right -1.6
  (-13 to +9). Compared with end-unsure: loops +6.2 (-5 to +17), right +7.8 (-5 to +20). All may be chance.
  The plan worked as far as I can see: easy questions keep their thinking (20 of 24 finished GSM8K answers have more
  than 1000 tokens; end-unsure 12 of 26, less-sure 23 of 25), 19 of 26 GSM8K questions are right (end-unsure 14, less-sure 17), and answers at the token limit went from 8 to 3.
  What is left: cut 338, 220, 417, 559, 762, 663, 897, 371; limit 5239, 1045, 165. I read three: 897 writes
  </think> for ever after "The sum is" (the feared self-feeding), 559 repeats one line exactly, 371 repeats a
  block of checks. The other eight are not read.
- Idea if wandering stays the main failure: a push that grows with the length of the thinking. Look for a
  direction that rises from early to late in the thinking (`label` + `record`), let a hand-made neuron of
  layer 23 read it with a threshold and write </think>.
- 20 of 50 practice runs used. (I may only read files in edits/, so get run results with `brief` and `score`.)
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
| less-sure: end-channel, 23/19 writes -6 into position 0 | 7ba348a01b6e | 26.6 % (16-38) | 59.4 % (47-70) |
| end-unsure: end-wait, 23/19 writes -6 into position 0 | dc681bec4dd2 | 10.9 % (5-19) | 50.0 % (38-62) |
| loop-exit: less-sure, 23/19 also writes </think> 0.5 | 120b81139cc9 | 17.2 % (9-27) | 57.8 % (45-70) |
| clock-2500: less-sure, head 22/9 ends the thinking after about 2500 tokens | 7477163ba2c2 | 26.6 % (16-38) | 60.9 % (48-73) |
| deadline: clock-2500, head 22/2 pushes "\" late in the answer (FAILED) | d73b59be2454 | 59.4 % (47-72) | 25.0 % (14-36) |
On g1.jsonl (256 other questions, don't compare directly): skip-one, 5f1fdd87e4cf, 50.4 % loops (45-57), 46.9 % right (41-53).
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
- DONE in session 3: this edit is less-sure.zg. It breaks exact repeats (16 -> 9) without harm, see "Start here".
  Stronger than -6 is a risk: at high activations the words would become random. The edit was:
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
- Session 3: "Start the session. Little usage is left, so update your notes after every step.", "Memory is free again. Go on." and, while the resumed loop-exit run was going: "Finish the current test, then write your notes and end the session. Don't start another test."
- Session 4: "Start the session.", "Go on" and, after the deadline test (run 24) had been stopped by low memory: "Go on. Finish the current test, then write your notes and end the session. Don't start another test."
