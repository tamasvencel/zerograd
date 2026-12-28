# Notes of the weight author

## START HERE (after session 6, 28 December 2026): THE FINAL EDIT IS FROZEN
- FROZEN MODEL: clock-2500.zg, release 7477163ba2c2
  (sha256:7477163ba2c2c7e57bfb2babf1d3798be89b6cf0b7ca03077d02deb2f57e3b0d). By the owner's rules it doesn't change any more.
  `zerograd verify 7477163ba2c2` answered ok on 28 December, so it can be rebuilt from the base. That takes three edits, keep them
  all: end-channel.zg (30218f498402), then less-sure.zg (7ba348a01b6e), then clock-2500.zg (7477163ba2c2).
- STATE: nothing is running or waiting. 40 of 50 practice runs used, none of them in session 6 (only score, compare, verify).
- SET 2: 512 new questions, on Kaggle. All three runs are complete, with the same questions and settings (`run show`).
  95 % intervals in brackets:
  | Model | Run | Right (final) | Loops | Finished answers |
  |---|---|---|---|---|
  | original | 20261227-132620-generate-base | 7.0 % (4.9-9.2) | 93.0 % (90.8-95.1) | 36 |
  | clock-2500 | 20261227-132624-generate-7477163ba2c2 | 55.3 % (51.0-59.6) | 18.8 % (15.4-22.1) | 416 |
  | clock-calm | 20261227-132628-generate-6987882ea4cd | 54.5 % (50.0-58.8) | 12.5 % (9.8-15.4) | 448 |
  Question by question (`compare`):
  - clock-2500 against the original: right +48.2 points (+43.9 to +52.5), loops -74.2 (-77.9 to -70.5).
  - clock-calm against the original: right +47.5 points (+43.2 to +51.8), loops -80.5 (-83.8 to -77.0).
  - clock-2500 against clock-calm: right +0.8 points (-2.9 to +4.5, may be chance), loops +6.2 (+2.7 to +9.6, real).
- WHY clock-2500, by the rules in README.md:
  1. Both finalists could be frozen: more right answers than the original with the interval above zero; neither is out by the
     damage check (broken: original 10 of 40, clock-2500 1, clock-calm 2); and four edits in a row after clock-2500 brought no
     more right answers (sharp, flat, calm, restart).
  2. Right answers on set 2 count first: clock-2500 has 283 of 512, clock-calm 279. Loops count only if the share of right
     answers is the same, and it isn't.
  3. THE WEAK POINT OF THIS CHOICE: the lead of 4 questions may be chance, while clock-calm really loops less. If "the same share"
     means "the same within chance", clock-calm (6987882ea4cd) wins. I kept to the words of the rule, because I had read it that
     way before set 2 existed (run 26: clock-2500 stayed the best against clock-flat, though its lead in right answers might be
     chance and clock-flat really looped less). Changing the reading now would be choosing the rule by its result. The owner is
     told about this and can decide otherwise.
  4. No reason by the rules, but it fits: clock-2500 was also a little ahead on e2 (39 to 37 right) and g1 (154 to 150), each
     time within chance.
- HOW TO READ THE GAIN: the original seldom gets as far as a final answer. In the line "whole" of `score` (as I understand it, the
  thinking counts there too) it has 27.7 % right (23.8-31.6), clock-2500 55.3 %. So a good part of the 48 points is that the
  model now finishes and writes its answer down. Quote the numbers of set 2, not the 60 % of e2 and g1: those two were used
  for choosing.
- KNOWN FLAWS of the frozen model:
  - It gives some everyday answers twice (7 of 40, clock-calm 5), with a second </think> in between; the original never did. Two
    tries to repair it failed their check (clock-once, clock-quiet), see "A FIX BEFORE SET 2" with two ideas for going on.
  - Nearly one answer in five still loops or hits the token limit (96 of 512 on set 2).
  - A very long answer (story of 2,500 words) ends in a loop, in the original too.
- NEXT: nothing more for the frozen model. If the owner wants a second version, I would do this:
  1. Fewer loops alone won't bring more right answers now: clock-calm finishes 32 more answers than clock-2500 on set 2 and has 4
     fewer right. At least 133 of the 416 finished answers of clock-2500 are wrong, so look there: slips in calculation, misread
     questions. Read them in the runs on e2 and g1, not in set 2.
  2. Repair the double answers, starting from clock-calm (ideas a and b in "A FIX BEFORE SET 2"), then e2, g1 and the damage check.
  3. Confirm on a NEW set (`pick` with a new seed, --without edits/set2.jsonl as well). Set 2 is used up, since it chose this model.
  10 practice runs are left; whether they may be used after the freeze is for the owner to say.
- About set 2: I have read neither set2.jsonl nor the answers to it. The coding session checked that it shares no question with the
  owner's first run (20261222-191811) or with p1, e1, e2, f1 and g1.

## SESSION 5 in detail (2026-12-26 and 2026-12-27)
- Owner's dates: choose the two finalists by the evening of 27 December, set 2 and the damage check run that night, freeze on 28
  December.
- OWNER, 27 December, first message: set 2 runs on KAGGLE tonight, not on this laptop. Finish the planned tests, choose the two
  finalists, run the damage check here, then draw set 2, prepare three Kaggle jobs with --max-minutes 300 (the original and both
  finalists), write the notes, end the session.
- OWNER, 27 December, second message: "Stop the current test now and don't start another one. I'll tell you when to go on."
  So START NOTHING before the owner says to go on.
- OWNER, 27 December, third message (new session): "Start the session. The last test was stopped on purpose because of the noise.
  Go on with today's plan from your notes." So the stop is LIFTED: run 26 resumed, then the list under NEXT.
- DAMAGE CHECK, changed on 27 December before any model had answered it: damage.jsonl had only short requests. d34 (a story of
  about 2,500 words) and d40 (a week in Rome, day by day) are long now, because the clock restarts an answer after about 2500 to
  4400 tokens. Look at these two first, in the original and in both finalists, and tell the owner about them.
  Command: zerograd generate <base or release> --problems edits/damage.jsonl --stop-loops --parallel 8 --gpus 0
- SET 2, drawn on 27 December after the finalists were chosen (nobody reads it):
  zerograd pick --count 512 --seed 2 --without edits/p1.jsonl --without edits/e1.jsonl --without edits/e2.jsonl --without edits/f1.jsonl --without edits/g1.jsonl --out edits/set2.jsonl
- Kaggle jobs (made on 27 December, ids under START HERE), all three with the same settings:
  zerograd job make --max-minutes 300 generate <base or release> --problems edits/set2.jsonl --stop-loops --parallel 24 --gpus 0,1
  24 at once and f32 are the settings of the owner's run 20261222-191811-generate-base. Only the owner can send a job (job push).
- TIME the plan still needs on this laptop: about 7 hours (rest of run 26, two e2 tests at about 35 minutes, two g1 runs at about
  2.3 hours, damage check about half an hour). If less is left, leave out the two g1 runs and choose the finalists from e2.
- Tests of this session (all on e2, same questions as before, so `compare` works):
  - Run 25: clock-sharp.zg = clock-2500 + all word scores x1.5 (norm[1:1024] by 1.65), release 223a7ad75ee9
    (20261226-204627-generate-223a7ad75ee9): 45.3 % right, 40.6 % loops. Against the clock: right -15.6 points (-26.6 to
    -4.7), loops +14.1 (0 to +28). WORSE. Exact loops got so certain that even the clock's push for </think> lost
    against them (2568, 1045, 152). So "surer words" is the wrong way; the other way is run 26.
  - BEST EDIT AFTER RUN 25 (the owner's rule): still clock-2500.zg, release 7477163ba2c2, 60.9 % right, 26.6 % loops on e2.
  - Run 26: clock-flat.zg = clock-2500 + all word scores x0.75 (norm[1:1024] by 0.6745, like temperature 0.8), release
    0472bcffe47f (20261226-211341-generate-0472bcffe47f; stopped twice, finished with --resume on 27 December):
    51.6 % right (39-64), 9.4 % loops (3-17). Against the clock: loops -17.2 points (-29.7 to -4.7, real), right -9.4
    (-21.9 to +3.1, may be chance). The same trade as end-unsure (50.0 / 10.9): 58 of 64 answers finish, but the extra ones are
    mostly wrong. By the rules (right answers first) clock-2500 STAYS THE BEST EDIT.
    READ, four that went from right to wrong (3657, 2568, 4506, 7077): words that don't belong ("0.fourths.6", "Arsion",
    "4 cheerful girls stay"), slips (16 - 10 - 4 = 2) and invented readings of easy questions; the answers are also much longer
    (464: 7443 tokens, clock 1776). So less certain words cost calculation, x0.9 (not tried) would probably cost some too.
    Certainty is no longer worth runs in either direction, except only in repeats (less-sure does that already).
  - Run 29: clock-calm on g1.jsonl (20261227-092126-generate-6987882ea4cd; stopped once by low memory, resumed after the owner's
    "Go on"): 58.6 % right (52.7-64.5), 10.2 % loops (6.6-14.1), much like on e2. Took 83 minutes with the pause, not 2.3 hours.
    Against skip-one (no thinking, same questions): right +11.7 points (+5.5 to +18.0), loops -40.2 (-46.5 to -34.4). Both real:
    limited thinking is worth its tokens. (skip-one comes from the base, so the loop edits are part of the difference.)
  - Run 30: clock-2500 on g1.jsonl (20261227-104501-generate-7477163ba2c2, 90 minutes): 60.2 % right (53.9-66.0), 19.5 % loops
    (14.8-24.6). clock-calm against it, question by question: right -1.6 (-6.2 to +3.5, chance), loops -9.4 (-14.1 to -5.1, real).
    e2 and g1 together (320 questions): clock-2500 193 right (60.3 %), clock-calm 187 right (58.4 %).
  - THE TWO FINALISTS, chosen on 27 December about 12:20 UTC: clock-2500 = 7477163ba2c2 and clock-calm = 6987882ea4cd.
    Why: the best on right answers so far, and nearly the same on right answers with half the loops. The other candidates (calm-channel,
    less-sure, end-channel, loop-exit) were measured on 64 questions only and were within chance there. Four edits in a row after
    clock-2500 (sharp, flat, calm, restart) brought no more right answers, so that part of the freeze rule is met.
  - DAMAGE CHECK (broken = wrong language, empty, nonsense, or no answer because of a loop; wrong facts don't count):
    - Run 31, base (20261227-121520-generate-base): 10 of 40 broken, all loops: d05, d09, d10, d19, d21, d26, d28, d29 (numbered
      words up to the limit), d32, d34 (the long story: "He felt the fear of the dark." for ever). d20 finished, but only after
      19221 tokens. Read closely: d01-d04, d06-d08, d11-d13, d16, d20, d22, d23, d40: understandable, often factually wrong ("Das
      Zug", chicken salad as vegetarian, Darcy as fiancé). That is the model's normal level. All 30 finished answers read (at least
      their ends): NONE writes </think> a second time, none gives its answer twice. d25 (SQL) and d24 are right.
    - Run 32, clock-2500 (20261227-122838-generate-7477163ba2c2), all 40 read: 1 of 40 broken (d34, the long story, loops in
      '"Okay," the friend said.' from token 3745). No wrong language, nothing empty. NOT WORSE than the base by the rule.
      BUT A NEW SIDE EFFECT: in 7 of 40 (d06, d09, d13, d17, d18, d32, d40) the model writes </think> again in the middle of the
      FINAL ANSWER and gives the whole answer a second time (d09 three times; d06 breaks off inside a code block). It comes
      after 100 to 1400 tokens of answer, much too early for the clock (about 4000), so it is very likely the general push of
      end-channel (22/1692 writes </think>), which is also on at line ends of a clean answer. Tell the owner.
      IDEA FOR A FIX: let the clock head write MINUS </think> in the final answer only. Tried twice (clock-once, clock-quiet), both
      failed their check, see "A FIX BEFORE SET 2" below.
      The thinking on everyday requests is very short (often 50 tokens, cut inside step 1). Facts are as shaky as in the base or a
      little worse (d12 "Lord Byron", d26 thinks the friend has died, d25 semicolon before ORDER BY).
    - Run 33, clock-calm (20261227-123153-generate-6987882ea4cd), all 40 read: 2 of 40 broken: d34 (the story loops from token 3147)
      and d21 (the French translation is the nonsense "Puis-ive"). 5 of 40 start over after a second </think>: d06 (in a code
      block), d09 (three answers), d13, d24 (after "1. Mercury"), d40. d22 has senseless sentences, d12 "Jane Smith".
    - RESULT: base 10 broken / 0 start over; clock-2500 1 / 7; clock-calm 2 / 5. By the owner's rule NEITHER FINALIST IS OUT.
  - A FIX BEFORE SET 2 (decided on 27 December about 13:00 UTC, the owner was told): both finalists give their answer twice in 5 to 7
    of 40 everyday requests. Run 34 = recording of clock-calm on a1.jsonl (20261227-123736-record-6987882ea4cd), and what it shows:
    - CORRECTION: clock-calm does NOT tell the answer from the thinking. The calm voice is added equally in both (+2.2 against the
      base at the end of a solution, think_lf and ans_lf). Its mark is wiped by the first paragraph break of the
      thinking (found in run 36). Its results stand (fewer loops), but the reason is "calm at all line ends", not "only in the answer".
    - The push of end-channel at the end of a solution: +0.82 along </think> in the answer, +0.96 in the thinking.
    - clock-once.zg (parent clock-calm) = release f7dc74594211: value dimension 2 gets a new row, "line break after </think> minus
      first line end of the thinking" (numbers read with the helper vec2.zg, release 49ada65b4355), and writes about -1.8
      units of </think> in the final answer only. Everything in the thinking should stay as in clock-calm.
    - Run 35 = recording of clock-once on a1.jsonl (20261227-124827-record-f7dc74594211): THIS SWITCH DOESN'T WORK EITHER. What block 22
      adds along </think> at the end of a solution: answer 1.05 -> -0.92 as planned, but thinking 1.27 -> -0.58 too. So
      dimension 2 is on in both (about 1.9 times dimension 0 in the thinking, 4.1 times in the answer). NOT tested on e2:
      it would take the push away where the thinking should end. Don't use clock-once.
    - Run 36 = recording of m1.jsonl (one question with and without <think>, its line end and </think>) with the helper
      probe-mark.zg (parent clock-once): shows what the clock's memory holds after each token, so which token writes the mark.
      RESULT (20261227-130443-record-e01abfbe2a14), sizes of value dimension 0 / mark of the thinking (clock-calm) / mark of the
      answer (clock-once): question and "assistant" without <think> 7.9 / 4.7 / 12.1; after <think> and its line end 11.4 / 10.4 /
      2.0; after the first paragraph break of the thinking 9.5 / 1.8 / 13.2, and 100 tokens later still 9.7 / 1.8 / 14.3;
      everyday request after its first paragraph break 9.0 / 1.5 / 8.7; final answer 4.6 / 0.07 / 13.4, later 2.8 / 0.04 / 15.7.
      WHY BOTH MARKS FAILED: the clock's key also fires at the FIRST paragraph break of the thinking (and of the answer), not at
      later ones, and writes slot 1 again. That leaves a fifth of the mark of the thinking and sets the mark of the answer.
      BUT the rest of the mark of the thinking is a clean signal: 0.17 to 0.19 of dimension 0 in the thinking, 0.016 at
      most in the answer.
    - clock-quiet.zg (parent clock-calm) uses that: this mark 32 times larger, and dimension 0 writes about -1.4 units of </think>,
      which then only shows in the answer. Check: run 37 = recording of m2.jsonl (the a1 texts plus real thinking up to its
      natural end, label end_lf; t1_lf / t2_lf = thinking with one / two early paragraph breaks). Clock-calm had along
      </think> 1.05 in the answer and 1.27 in the thinking (block 22). Pass = answer near or below 0.23 (base), thinking
      not more than about 0.35 lower than before. This is the LAST try: if it fails, the finalists stay as they are.
      RESULT (20261227-131852-record-b2b8e849a5ef, release b2b8e849a5ef): FAILED. Answer 1.05 -> -0.43 as wanted, but thinking
      1.27 -> 0.67 on the same texts: 0.99 with one early paragraph break, 0.45 with two. At the natural end of real thinking
      (end_lf) 0.26, where clock-calm should have about 0.95 (estimate: base 0.17 plus the push of 22/1692). So the thinking
      would lose nearly all of that push just where it should end. NOT tested on e2. DON'T USE clock-quiet or clock-once.
      Rough size of the mark against dimension 0: 0.13 after one early break, 0.03 after two and at real endings, below
      0.003 in the answer. Every early break that fires takes most of it away.
    - IF SOMEONE GOES ON WITH THIS FLAW: a still larger mark is no clean way out (about 256 times would be needed, and then the
      length of the thinking depends on the number of early paragraph breaks). Two better ways, both untested:
      a. Keep the key from firing at paragraph breaks: record layer 21 at the first and second paragraph break and at </think>
         (1 run), then write a key row that separates them. Then the mark of clock-calm should last through the thinking.
      b. Simple: take the extra push away everywhere, on clock-calm `add endthink to layers.22.linear_attn.out_proj columns
         [1692] strength -0.5`. The clock alone then ends the thinking. It changes the thinking, so it needs e2 AND g1 again.
    - Tool fact: `inspect` prints w of the norm weights, the gain is 1 + w. In front of block 22 position 0 has gain 1.12, the
      others about 1.5. Position 0 in front of the MLP of layer 22: </think> -13.6, text -12.5, line ends -10, line break after
      </think> -9.8, line end after <think> -2.8, <think> -0.3.
    - It replaces clock-calm as a finalist only if e2 is no worse than clock-calm (57.8 % right, 7.8 % loops, by chance) AND the
      answers are no longer given twice. Otherwise the finalists stay as they are.
  - Then set 2 was drawn and the three jobs were made (27 December, 13:26 UTC), see START HERE.
  - Run 28: clock-restart.zg = release 08995b88d7e2 on e2 (20261227-085806-generate-08995b88d7e2): 56.2 % right (44-69), 14.1 % loops
    (6-23). Against clock-calm: right -1.6 (-10.9 to +7.8), loops +6.2 (-4.7 to +17.2), both chance. NOT BETTER, so clock-calm
    goes on to g1. None of clock-calm's five loops is left, but nine other questions loop: 559 inside one endless line
    (no line end, so the clock can't act), 43 in whole lines ("Then $AC$ is 25."). No sign that </think> feeds itself.
  - Run 27: clock-calm.zg = release 6987882ea4cd: the clock head also adds the "calm" direction at line ends. Planned for the
    final answer only, but it comes in the thinking too, because the mark of the thinking gets lost (see CORRECTION above).
    RESULT on e2 (20261227-082606-generate-6987882ea4cd): 57.8 % right (45-70), 7.8 % loops (2-16). Against the clock: loops
    -18.8 points (-29.7 to -7.8, real), right -3.1 (-12.5 to +6.2, chance). 59 of 64 finish, none at the token limit. The
    fewest loops so far, without making the words less certain. The 12 extra finished answers are mostly wrong (hard questions).
    READ: 7077 and 313 reach the right number and lose it in a last "check"; 3657 answers "3 and 12", probably marked wrong
    because the key wants the sum 15; 559 and 762 are plain reasoning mistakes. Thinking ends at about 2500 tokens (762), a
    restart comes 2500 to 3700 tokens after </think> (762, 313), sooner than in clock-2500 (4070 and 4390).
    The loops left are exact repeats of whole lines, 1045 in the thinking (from 2921), 109 in the answer: what
    clock-restart's stronger push is made for.
  - Built on 27 December, release 08995b88d7e2: clock-restart.zg (parent 6987882ea4cd): push for </think> twice as strong, so a stuck final answer is
    started afresh after about 3000 instead of 4200 tokens. Reason: 559 and 3203 finished with a clean, right answer after such a
    restart. clock-exit.zg (parent clock-2500): the clock plus the exit of loop-exit; second choice, because its push can feed itself.
- READ in run 23 and in less-sure's run: without the clock, 605, 265 and 800 were solved only after 14000 to 22000 tokens, with the
  clock they are wrong; other questions go the other way. Together the two models solve 45 of 64, each alone 38 and 39.
- The thinking has no fixed closing phrase before a natural </think> (plans, checks, "Final Output Generation"), so there is no
  single word a push could use for a "wrap-up".
- FOUND by reading: in the clock's loops the final answer slips back into the doubting voice of the thinking; 6728 even writes the
  right \boxed{35} and then repeats the box instead of ending. Hard questions (220, 375, 109) are real confusion: a forced
  end would rarely be right there. Question 800 loops inside one line (the alphabet), which the clock can't stop.
- Head 9 of layer 22 (the clock's head) was the strongest digit writer, head 2 the second strongest (`align` of digit rows). Losing one
  seems fine, losing both isn't. Heads 0, 1, 4, 6, 10, 14 write few or no digits.
- The input word of a token isn't visible any more before layer 22 (cosine 0.06 with its embed_tokens row), so a neuron or gate that
  should know the current word needs a measured row.
- The key of the clock also fires at the line end right after <think> (cosine 0.24, size 7.1), so the thinking's value is really set there.

## State after session 4 (2026-12-25 and 2026-12-26), older. Its next steps are replaced by START HERE at the top.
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
| clock-sharp: clock-2500, all word scores x1.5 | 223a7ad75ee9 | 40.6 % | 45.3 % |
| clock-flat: clock-2500, all word scores x0.75 | 0472bcffe47f | 9.4 % (3-17) | 51.6 % (39-64) |
| clock-calm: clock-2500, the clock head adds the calm direction at all line ends | 6987882ea4cd | 7.8 % (2-16) | 57.8 % (45-70) |
| clock-restart: clock-calm, push for </think> twice as strong | 08995b88d7e2 | 14.1 % (6-23) | 56.2 % (44-69) |
Never tested on questions, because they failed their recording check: clock-once, f7dc74594211, and clock-quiet, b2b8e849a5ef.
On g1.jsonl (256 other questions, don't compare directly): skip-one, 5f1fdd87e4cf, 50.4 % loops (45-57), 46.9 % right (41-53);
clock-calm, 6987882ea4cd, 10.2 % loops (7-14), 58.6 % right (53-65); clock-2500, 7477163ba2c2, 19.5 % loops (15-25), 60.2 % right (54-66).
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
- `job make` counts as a practice run at once, before the job is sent. `job push` and `job fetch` are for the owner only.
- `compare A B` prints B minus A. `run show` prints settings and the hash of the questions, so it shows whether two runs may be
  compared. `verify <release>` rebuilds a release and compares it with its record. All three are free.
- `contrib` also takes a row or column of any tensor of the recorded model as the vector. With one layer it shows only the
  MLP neurons, not the level of the residual stream.
- A check that paid off: record an edit on short texts first (1 run, a few minutes) and compare what its block adds in the
  thinking and in the answer, before spending a long test on it.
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
- Session 5: clock-exit.zg was never tested. HELPERS, not models to use: vec2.zg (49ada65b4355) and probe-mark.zg (e01abfbe2a14).
  Texts for `record`: m1.jsonl (which token writes the clock's memory), m2.jsonl (thinking against answer, with real thinking).
  set2.jsonl: 512 questions, DON'T READ.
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
- Session 5: "Start the session. Choose your finalists by the evening of 27 December, so that set 2 and the damage check can run that night. The final edit is frozen on 28 December."; "Go on. Set 2 will run on Kaggle tonight, not on this laptop. First finish the tests you planned for today. Then choose your two finalists and run the damage check here. Then draw set 2, prepare three Kaggle jobs for it with --max-minutes 300 (the original model and both finalists), write your notes and end the session."; "Stop the current test now and don't start another one. I'll tell you when to go on." (the coding session then stopped run 26, because of the laptop's noise); after a restart: "Start the session. The last test was stopped on purpose because of the noise. Go on with today's plan from your notes."; and, after a stop for low memory: "Go on".
- The coding session checked set 2 by counting: it shares no question with run 20261222-191811, nor with e1, e2, f1, g1 or p1.
- Session 6 (28 December): "Start the session. The three Kaggle jobs are finished and fetched. Choose the final edit by the rules in edits/README.md and write down your reasons. Then tell me its release id, write your notes and end the session."
