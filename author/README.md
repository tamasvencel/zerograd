# Sessions in which Claude writes weights

In these sessions Claude can run `zerograd` and write files in `edits/`, and nothing else. It doesn't see the rest of the project, its own memory, or the internet. Everything zerograd shows it is logged in `logs/exposure.jsonl`. That file and most question files quote questions of the datasets, so git holds `logs/commands.jsonl` and `edits/questions.json` instead.

`zerograd` below means `target\engine\release\zerograd.exe`, made by `build-engine.cmd`. Run everything from the project folder, in a normal terminal.

## Start

1. Turn author mode on. The very first time, also log what Claude already knew:

       zerograd author start --knows author/PRIOR.md

   After that, without `--knows`:

       zerograd author start

2. Start the session:

       python author/start.py

   It uses Opus 5.6 at max effort, which costs a lot of usage. Check `/usage` first.

Type `Start the session.` as the first message, and later only things that aren't hints. The owner's messages go into `edits/notes.md`.

Claude starts by running `zerograd brief` and reading `edits/notes.md`, its own notes from the last session. It remembers nothing else.

## One round

Commands marked *owner* only work with author mode off, so they come after the session has ended.

| Step | Command | Practice runs |
|---|---|---|
| Pick practice questions | `zerograd pick --count 256 --seed 1 --out edits/set1.jsonl` | 0 |
| Prepare a job that answers them | `zerograd job make generate <model> --problems edits/set1.jsonl --parallel 24 --stop-loops` | 1 per 512 answers |
| *Owner:* send it, later get the results, and score them once | `zerograd job push <run>`, `zerograd job fetch <run>`, `zerograd score <run>` | 0 |
| How many are right, how many loop | `zerograd score <run>`, `zerograd compare <run A> <run B>` | 0 |
| Read some answers | `zerograd answers <run>`, `zerograd answers <run> <id>` | 0 |
| Mark where loops begin | `zerograd label <run>` | 0 |
| Prepare a job that records the model's internal values on them | `zerograd job make record <model> --texts runs/<run>/texts.jsonl` | 1 per 1,024 texts |
| *Owner:* send it, get the results | as above | 0 |
| Find where the loops come from | `mean-diff`, `contrib`, `align`, `lens`, `similar`, `inspect` | 0 |
| Write an edit and apply it | `zerograd check edits/<name>.zg`, `zerograd apply edits/<name>.zg` | 0 |

Then the next round starts with the edited model and the same questions.

**What a round costs.** The two GPUs together write about 2 million tokens per hour, and an answer of the original model takes about 8,000 with early stopping. So 256 questions take about 1 GPU hour, and 512 about 2. An edited model that loops less takes less time. Kaggle gives 30 GPU hours a week.

The author can only look into runs it made itself in author mode: their answers, recordings and vectors. Of your runs it sees the totals, and of runs on test questions nothing. The files it hands to a command must be its own too: `edits/<name>.zg`, `edits/<name>.jsonl`, or the texts that `label` made.

**On the laptop's GPU,** `generate` with `--gpus 0 --parallel 8` writes about 390 tokens per second (measured 2026-12-24 on an RTX 5050 with 8 GB), so 256 questions of the original model take about 1.5 hours, without a weekly limit. More than 8 at once can fill its memory and get much slower. `record` still runs on the processor. Compare only runs from the same kind of machine: rounding differs a little.

For a run on the laptop, set `--max-minutes` below the shell tool's time limit, so that `generate` ends by itself instead of being stopped. Then go on with `--resume`.

If a run didn't finish everything, going on with `--resume` costs no practice runs. If you give practice runs back with `zerograd author refund`, the author can no longer read that run.

## End

1. Check that Claude has updated `edits/notes.md`, then close the session: press `Ctrl+C` twice. (`/exit` and other slash commands are off.) If it says that something is still running, choose "Exit and stop tasks". Don't continue it with `claude --resume`: that would open it without the locks.
2. Turn author mode off, and confirm by typing `stop`:

       zerograd author stop

3. Run `python tools/record/public_record.py`, then commit `edits/`, `releases/`, `runs/` and `logs/`.

If Claude prepared a Kaggle job, send it now: `zerograd job push <run-id>`, later `zerograd job fetch <run-id>`. Both only work with author mode off. If Kaggle stopped the job, `zerograd job fetch <run-id> --unfinished` keeps the answers it has.

## Files

| File | What it does |
|---|---|
| `start.py` | starts the session with everything else switched off |
| `settings.json` | the permission rules |
| `guard.py` | checks every single action again before it happens |
| `test_guard.py` | tests for `guard.py` |
| `bin/zerograd` | the only program the session can run |
| `PRIOR.md` | what Claude knew beforehand: the first log entry |

`python author/start.py --test <copy of the project>` lets a small model try to break the rules, and checks that it can't. Do this after changing any of these files or after a big Claude Code update.
