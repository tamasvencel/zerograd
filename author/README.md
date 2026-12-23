# Sessions in which Claude writes weights

In these sessions Claude can run `zerograd` and write files in `edits/`, and nothing else. It doesn't see the rest of the project, its own memory, or the internet. Everything zerograd shows it is logged in `logs/exposure.jsonl`.

`zerograd` below means `target\engine\release\zerograd.exe`, made by `build-engine.cmd`. Run everything from the project folder, in a normal terminal.

## Start

1. Turn author mode on. The very first time, also log what Claude already knew:

       zerograd author start --knows author/PRIOR.md

   After that, without `--knows`:

       zerograd author start

2. Start the session:

       python author/start.py

   It uses Opus 5.6 at max effort, which costs a lot of usage. Check `/usage` first.

Claude starts by running `zerograd brief` and reading `edits/notes.md`, its own notes from the last session. It remembers nothing else.

## One round

Commands marked *owner* only work with author mode off, so they come after the session has ended.

| Step | Command | Practice runs |
|---|---|---|
| Pick practice questions | `zerograd pick --count 256 --seed 1 --out edits/set1.jsonl` | 0 |
| Prepare a job that answers them | `zerograd job make generate <model> --problems edits/set1.jsonl --parallel 24 --stop-loops` | 1 per 512 answers |
| *Owner:* send it, and later get the results | `zerograd job push <run>`, `zerograd job fetch <run>` | 0 |
| How many are right, how many loop | `zerograd score <run>`, `zerograd compare <run A> <run B>` | 0 |
| Read some answers | `zerograd answers <run>`, `zerograd answers <run> <id>` | 0 |
| Mark where loops begin | `zerograd label <run>` | 0 |
| Prepare a job that records the model's internal values on them | `zerograd job make record <model> --texts runs/<run>/texts.jsonl` | 1 per 1,024 texts |
| *Owner:* send it, get the results | as above | 0 |
| Find where the loops come from | `mean-diff`, `contrib`, `align`, `lens`, `similar`, `inspect` | 0 |
| Write an edit and apply it | `zerograd check edits/<name>.zg`, `zerograd apply edits/<name>.zg` | 0 |

Then the next round starts with the edited model and the same questions.

The author can only read answers of runs it made itself in author mode. Of your runs it sees the totals, and of runs on test questions nothing.

## End

1. Check that Claude has updated `edits/notes.md`, then leave the session with `/exit`.
2. Turn author mode off, and confirm by typing `stop`:

       zerograd author stop

3. Commit `edits/`, `releases/`, `runs/` and `logs/`.

If Claude prepared a Kaggle job, send it now: `zerograd job push <run-id>`, later `zerograd job fetch <run-id>`. Both only work with author mode off.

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
