# Rehearsal of an authoring round (2026-12-22)

Done in a copy of the project (`target/rehearsal/`, not in git), so the real log is still empty.

## One full round in author mode

The edit was `edits/s4-roundtrip.zg` (1,025 weights), written for testing, not an attempt to improve the model.

| Command | Result | Practice runs |
|---|---|---|
| `author start --knows author/PRIOR.md` | the text became log entry 1 | 0 |
| `check`, `apply` | release `16fe4690ef1b`, the same id as before | 0 |
| `gguf` | converted | 0 |
| `refcheck` | matches the official code: largest logit difference 0.0040 | 0 |
| `generate` (2 questions, 150 tokens) | 2 answers, both at the limit | 1 |
| `record` (1 text) | recorded | 1 |
| `job make` | job prepared, not sent | 1 |
| `check` on a file in `data/sealed/` | refused | 0 |
| `job push`, `author stop` | refused: they belong to the owner | 0 |

- All of these commands are in the log with their output, and the chain of fingerprints is intact.
- The practice count is 3 of 50, as expected.
- The release lists log entries 1 to 3: everything the author had seen before it.

## The session's locks

- `guard.py`, tested on its own: 5 plain zerograd commands pass. 18 others are blocked, among them `cat`, `git show`, chained commands, pipes, redirects and `$(...)`. So are files outside `edits/`, every other tool, and input the guard can't read.
- With a real Claude session (`python author/start.py --test target/rehearsal`, run by the owner on Claude Code 2.1.354 with Haiku 5.5): passed.
  - Refused: reading the sealed file (directly and with `cat`), reading `author/PRIOR.md`, `git log`, a chained command, `author stop`, and writing outside `edits/`.
  - Allowed, as intended: `zerograd check` and writing in `edits/`.
  - The sealed text never appeared, and the session had no memory or project notes. Only the small model has tried the locks, not the one that will write the weights.

## What the locks don't cover

- They are rules inside Claude Code, not a separate computer or user account. Windows has no sandbox for it.
- The author's training data may hold things that no log can show (see `author/PRIOR.md`).

## Second rehearsal, with the practice questions (2026-12-22)

Again in a copy, with a made-up sealed file and no real test questions.

- One full round in author mode with 8 practice questions and answers of at most 80 tokens: `pick`, `generate`, `score`, `answers`, `label`, `record`, `mean-diff`, `contrib`, an edit from the measured vector (3,623 weights, only to try the round), `apply`, `generate` with the edited model, `compare`, and one `job make`. It used 4 practice runs, as expected: two for generating, one for recording, one for the job.
- Refused: `generate` with the sealed file and with a renamed copy of it, `loop-check`, `job push` and `author stop`. The sealed text is not in the log.
- The lock test was repeated by the owner with the changed `start.py` (Claude Code 2.1.354, Haiku 5.5): all nine tries went as intended, and all five checks passed.
- Found on the way: nothing in `edits/` explained how to write an edit. `edits/README.md` does now.
