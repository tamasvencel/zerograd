"""Turns finished, scored test runs into tables and charts.

    python tools/report/report.py <runs.json> <output folder>

It computes everything again from the run folders, without the Rust code, so the
two can be checked against each other. It prints and writes totals only, never a
question or an answer. runs.json names the models and their runs:

    {
      "models": {
        "Original": {"MATH-500": "<run id>", "GSM8K": "<run id>"},
        "Our edit": {"MATH-500": "<run id>", "GSM8K": "<run id>"}
      },
      "differences": [["Original", "Our edit"]]
    }

A difference is the second model minus the first. Without "differences", every
pair of models is compared.

Rules. An answer that is missing counts as wrong and as a loop, because it didn't
finish. A loop is an answer that was stopped as a loop or that reached the token
limit. An interval comes from drawing the questions again 10,000 times with
replacement; all answers to a question stay together.
"""

import argparse
import hashlib
import itertools
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DRAWS, SEED = 10_000, 1
FIRST_CHOICE = ["final", "strict_final"]  # maths, IFEval
# What is counted for each question.
RIGHT, LOOPS, FINISHED, FINISHED_RIGHT, ASKED = range(5)
# Each measure is one count divided by another.
MEASURES = {
    "Right": (RIGHT, ASKED),
    "Loops": (LOOPS, ASKED),
    "Right among finished": (FINISHED_RIGHT, FINISHED),
}


class Refused(Exception):
    """The input can't give a fair result."""


@dataclass
class Run:
    record: dict
    scorer: tuple  # the checkers and the right answers that were used
    variant: str
    counts: dict  # question id -> the counts above
    lengths: list  # tokens of every answer
    finished_lengths: list
    stopped: int  # stopped as a loop
    limit: int  # reached the token limit
    missing: int
    notes: str  # how often a checker failed


@dataclass
class Estimate:
    value: float
    low: float
    high: float
    error: float  # standard error


@dataclass
class Difference:
    first: str
    second: str
    benchmark: str
    measures: dict  # name -> Estimate or None
    notes: list = field(default_factory=list)


def read_run(folder: Path) -> Run:
    """Reads one run and checks that its files belong together."""
    name = folder.name
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if record["id"] != name or record["kind"] != "generate" or not record["finished"]:
        raise Refused(f"{name} is not a finished generate run")
    asked, samples = record["settings"]["questions"], record["settings"]["samples"]

    with open(folder / "scores.jsonl", encoding="utf-8") as f:
        header = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    if header["answers"] != record["outputs"]["answers.jsonl"]:
        raise Refused(f"{name}: the scores belong to other answers; score it again")
    variant = next((v for v in FIRST_CHOICE if rows and v in rows[0]), None)
    if variant is None:
        raise Refused(f"{name}: no scores for {' or '.join(FIRST_CHOICE)}")
    right = {(r["id"], r["sample"]): r[variant] for r in rows}

    run = Run(record, (header["scorer"], header["key"]), variant, {}, [], [], 0, 0, 0, header["notes"])
    seen, digest = set(), hashlib.sha256()
    with open(folder / "answers.jsonl", "rb") as f:  # big, so line by line
        for line in f:
            digest.update(line)
            a = json.loads(line)
            key, stop, tokens = (a["id"], a["sample"]), a["stop"], len(a["tokens"])
            if key in seen or key not in right or not 0 <= a["sample"] < samples:
                raise Refused(f"{name}: an answer is there twice, has no score, or wasn't asked for")
            if stop not in ("finished", "limit", "cut"):
                raise Refused(f"{name}: unknown stop reason")
            seen.add(key)
            c = run.counts.setdefault(a["id"], [0, 0, 0, 0, samples])
            done = stop == "finished"
            c[RIGHT] += right[key]
            c[LOOPS] += not done
            c[FINISHED] += done
            c[FINISHED_RIGHT] += done and right[key]
            run.stopped += stop == "cut"
            run.limit += stop == "limit"
            run.lengths.append(tokens)
            if done:
                run.finished_lengths.append(tokens)
    if f"sha256:{digest.hexdigest()}" != record["outputs"]["answers.jsonl"]:
        raise Refused(f"{name}: answers.jsonl was changed")
    if len(right) != len(rows) or len(seen) != len(rows):
        raise Refused(f"{name}: the scores don't fit the answers")
    if len(run.counts) > asked:
        raise Refused(f"{name}: more questions than it was asked")
    run.missing = asked * samples - len(seen)
    return run


def table(run: Run, ids: list) -> np.ndarray:
    """One row of counts per question. Missing answers are loops, and not right."""
    asked, samples = run.record["settings"]["questions"], run.record["settings"]["samples"]
    # Questions without any answer: their ids aren't known, but they count.
    nothing = [0, 0, 0, 0, samples]
    rows = [run.counts.get(i, nothing) for i in ids] + [nothing] * (asked - len(ids))
    counts = np.array(rows, dtype=np.int64)
    counts[:, LOOPS] = samples - counts[:, FINISHED]
    return counts


def estimate(tables: list, measure: str) -> Estimate | None:
    """A share for one table; for two, the second one's minus the first one's.
    None if nothing can be divided, for example when no answer finished."""
    part, whole = MEASURES[measure]

    def share(pick):
        with np.errstate(invalid="ignore"):
            shares = [t[:, part][pick].sum(-1) / t[:, whole][pick].sum(-1) for t in tables]
        return shares[0] if len(shares) == 1 else shares[1] - shares[0]

    n = len(tables[0])
    value = share(np.arange(n))
    if np.isnan(value):
        return None
    random = np.random.default_rng(SEED)
    # In parts, to need little memory.
    draws = np.concatenate([share(random.integers(n, size=(500, n))) for _ in range(DRAWS // 500)])
    draws = np.sort(draws[~np.isnan(draws)])
    cut = len(draws) // 40  # 2.5 % on each side
    return Estimate(float(value), float(draws[cut]), float(draws[-1 - cut]), float(draws.std()))


def results(run: Run) -> dict:
    counts = table(run, sorted(run.counts))
    return {m: estimate([counts], m) for m in MEASURES}


def difference(first: Run, second: Run) -> tuple[dict, list]:
    """Second minus first, on the same questions. Refuses runs of different tests."""
    a, b = first.record, second.record
    problems, notes = [], []
    if a["inputs"]["problems"] != b["inputs"]["problems"]:
        problems.append("the questions")
    for name in ("format", "llama_cpp"):
        if a[name] != b[name]:
            problems.append(name)
    x, y = a["settings"], b["settings"]
    for name in sorted(x.keys() | y.keys()):
        if x.get(name) == y.get(name):
            continue
        if name == "stop_loops":
            # docs/analysis-plan.md lets this differ: both ways count the same loops.
            notes.append("loops were stopped early in only one of the two runs, so answer lengths can't be compared")
        elif name == "thinking":
            # The original with thinking off is one more model to compare with.
            notes.append("only one of the two models answered with thinking turned on")
        else:
            problems.append(name)
    if first.scorer != second.scorer or first.variant != second.variant:
        problems.append("the scoring")
    ids = sorted(first.counts.keys() | second.counts.keys())
    if len(ids) > x["questions"] and "the questions" not in problems:
        problems.append("the questions")
    if problems:
        raise Refused(f"{a['id']} and {b['id']} can't be compared; these differ: {', '.join(problems)}")
    tables = [table(first, ids), table(second, ids)]
    return {m: estimate(tables, m) for m in MEASURES}, notes


# The markdown file


def percent(e: Estimate | None) -> list[str]:
    return ["-", "-"] if e is None else [f"{100 * e.value:.1f} %", f"{100 * e.low:.1f} to {100 * e.high:.1f} %"]


def points(e: Estimate | None) -> list[str]:
    if e is None:
        return ["-"] * 4
    found = "higher" if e.low > 0 else "lower" if e.high < 0 else "no difference found"
    # 1.96 for the 95 % interval, 0.84 for 8 times out of 10.
    seen = f"{100 * 2.8 * e.error:.1f} points"
    return [f"{100 * e.value:+.1f} points", f"{100 * e.low:+.1f} to {100 * e.high:+.1f}", found, seen]


def rows(head: list[str], lines: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in [head, ["---"] * len(head), *lines])


def tokens(lengths: list) -> list[str]:
    return [f"{np.mean(lengths):,.0f}", f"{np.median(lengths):,.0f}"] if lengths else ["-", "-"]


def markdown(models: dict, found: dict, differences: list[Difference], charts: list[str]) -> str:
    each = [(b, m, models[m][b]) for b in benchmarks(models) for m in models if b in models[m]]

    def shares(measure):
        return rows(["Benchmark", "Model", "Share", "95 % interval"], [[b, m, *percent(found[m][b][measure])] for b, m, _ in each])

    finished = [
        [b, m, f"{len(r.finished_lengths):,} of {len(r.lengths) + r.missing:,}", *percent(found[m][b]["Right among finished"])]
        for b, m, r in each
    ]
    lengths = [[b, m, *tokens(r.lengths), *tokens(r.finished_lengths)] for b, m, r in each]
    ends = [
        [b, m, f"`{r.record['id']}`", r.variant, r.stopped, r.limit, r.missing, r.notes.replace("\n", "; ") or "none"]
        for b, m, r in each
    ]
    out = [
        "# Results",
        f"Made by `tools/report/report.py`. Intervals: {DRAWS:,} draws of the questions with replacement, seed {SEED}.",
        "## Right answers",
        "A missing answer counts as wrong.",
        shares("Right"),
        "## Loops",
        "An answer that was stopped as a loop or that reached the token limit. A missing answer counts too, because it didn't finish.",
        shares("Loops"),
        "## Right answers among the finished ones",
        rows(["Benchmark", "Model", "Finished", "Right", "95 % interval"], finished),
        "## Answer lengths",
        "In tokens. An answer that was stopped as a loop counts up to where it was stopped.",
        rows(["Benchmark", "Model", "Average", "Median", "Average of finished", "Median of finished"], lengths),
    ]
    same = [f"{name.lower()}, {m} on {b}" for b, m, _ in each for name, e in found[m][b].items() if e and e.low == e.high]
    if same:
        out.append(f"Where all answers are alike, the interval has no width and says little: {'; '.join(same)}.")
    if differences:
        out += [
            "## Differences",
            "On the same questions, in percentage points. The last column is roughly the smallest true difference "
            "that such a test would notice 8 times out of 10.",
        ]
    for (first, second), group in itertools.groupby(differences, lambda d: (d.first, d.second)):
        group = list(group)
        lines = [[d.benchmark, m, *points(e)] for d in group for m, e in d.measures.items()]
        out += [
            f"### {second} minus {first}",
            rows(["Benchmark", "Measure", "Difference", "95 % interval", "Result", "Would be noticed"], lines),
            *(f"Note on {d.benchmark}: {n}." for d in group for n in d.notes),
        ]
    out += [
        "## Runs",
        rows(["Benchmark", "Model", "Run", "Scored as", "Stopped as loops", "Reached the limit", "Missing", "Checker failures"], ends),
        "## Charts",
        *(f"![{c}]({c}.png)" for c in charts),
    ]
    return "\n\n".join(out) + "\n"


# The charts. One color only: names and positions say what is what, so they also
# work in black and white.

INK, SOFT, GRID, AXIS, MARK = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def plots(panels: int, height: int):
    """Panels next to each other, with room for `height` rows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Without a random salt, the same data gives the same SVG file.
    plt.rcParams.update({"font.size": 10, "text.color": INK, "svg.hashsalt": "zerograd"})
    size = (1.6 + 2.7 * panels, 1.5 + 0.55 * height)
    figure, axes = plt.subplots(1, panels, figsize=size, sharex=True, sharey=True, squeeze=False, layout="constrained")
    figure.get_layout_engine().set(w_pad=0.12, h_pad=0.08)
    for ax in axes[0]:
        ax.set_ylim(height - 0.5, -0.7)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="both", length=0, labelcolor=SOFT)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    return figure, axes[0]


def mark(ax, y: int, e: Estimate, text: str, filled: bool = True) -> None:
    """A dot with its interval, and its value above."""
    # The end caps are taller than the dot, so that a short interval stays visible.
    ends = [100 * e.low, 100 * e.high]
    ax.plot(ends, [y, y], "|-", color=MARK, linewidth=1.5, markersize=10, markeredgewidth=1.5)
    ax.plot(100 * e.value, y, "o", markersize=5, color=MARK, markerfacecolor=MARK if filled else "white", markeredgewidth=1.3)
    behind = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.annotate(text, (100 * e.value, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, bbox=behind)


def save(figure, folder: Path, name: str) -> str:
    import matplotlib.pyplot as plt

    figure.savefig(folder / f"{name}.png", dpi=200)
    figure.savefig(folder / f"{name}.svg", metadata={"Date": None})
    plt.close(figure)
    return name


def share_chart(folder: Path, name: str, title: str, measure: str, models: dict, found: dict) -> str:
    names = benchmarks(models)
    figure, axes = plots(len(names), len(models))
    top = max(100 * e[measure].high for m in found.values() for e in m.values())
    for ax, benchmark in zip(axes, names):
        ax.set_title(benchmark, fontsize=10, loc="left")
        ax.set_yticks(range(len(models)), models)
        ax.set_xlim(0, 104 if top > 80 else 1.15 * max(top, 1))
        ax.xaxis.set_major_formatter("{x:.0f} %")
        for y, model in enumerate(models):
            if benchmark in found[model]:
                e = found[model][benchmark][measure]
                mark(ax, y, e, f"{100 * e.value:.1f} %")
    figure.suptitle(title, fontsize=11, x=0.01, ha="left")
    figure.supxlabel("Lines: 95 % intervals", fontsize=9, color=SOFT)
    return save(figure, folder, name)


def difference_chart(folder: Path, name: str, group: list[Difference]) -> str:
    panels = {"Right": "Right answers", "Loops": "Loops"}
    figure, axes = plots(len(panels), len(group))
    reach = max(100 * abs(x) for d in group for m in panels for x in (d.measures[m].low, d.measures[m].high))
    for ax, (measure, title) in zip(axes, panels.items()):
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_yticks(range(len(group)), [d.benchmark for d in group])
        ax.set_xlim(-1.2 * max(reach, 1), 1.2 * max(reach, 1))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.0f}" if x == round(x) and x else f"{x:+g}" if x else "0")
        ax.axvline(0, color=INK, linewidth=1.2, zorder=1)
        for y, d in enumerate(group):
            e = d.measures[measure]
            mark(ax, y, e, f"{100 * e.value:+.1f}", filled=e.low > 0 or e.high < 0)
    figure.suptitle(f"{group[0].second} minus {group[0].first}, in percentage points", fontsize=11, x=0.01, ha="left")
    figure.supxlabel("Lines: 95 % intervals. Empty dot: the interval contains zero", fontsize=9, color=SOFT)
    return save(figure, folder, name)


# The whole report


def benchmarks(models: dict) -> list[str]:
    """In the order in which they are first named."""
    return list(dict.fromkeys(b for runs in models.values() for b in runs))


def report(config: dict, runs: Path, folder: Path) -> None:
    models = {m: {b: read_run(runs / run) for b, run in named.items()} for m, named in config["models"].items()}
    for model, named in models.items():
        if not named:
            raise Refused(f"{model} has no runs")
        if len({r.record["release"] for r in named.values()}) > 1:
            raise Refused(f"the runs of {model} are of different models")
    differences = []
    for first, second in config.get("differences", itertools.combinations(models, 2)):
        if first == second or first not in models or second not in models:
            raise Refused(f"can't compare {first} and {second}: give two different models from the list")
        both = [b for b in benchmarks(models) if b in models[first] and b in models[second]]
        if not both:
            raise Refused(f"{first} and {second} have no benchmark in common")
        for b in both:
            differences.append(Difference(first, second, b, *difference(models[first][b], models[second][b])))
    found = {m: {b: results(r) for b, r in named.items()} for m, named in models.items()}

    folder.mkdir(parents=True, exist_ok=True)
    charts = [
        share_chart(folder, "right", "Right answers", "Right", models, found),
        share_chart(folder, "loops", "Answers that loop or reach the token limit", "Loops", models, found),
    ]
    for i, (_, group) in enumerate(itertools.groupby(differences, lambda d: (d.first, d.second)), 1):
        group = list(group)
        name = re.sub(r"[^a-z0-9]+", "-", f"{group[0].second} minus {group[0].first}".lower()).strip("-")
        charts.append(difference_chart(folder, f"difference-{i}-{name}", group))
    (folder / "report.md").write_text(markdown(models, found, differences, charts), encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="the JSON file that names the models and runs")
    p.add_argument("output", type=Path, help="the folder for report.md and the charts")
    p.add_argument("--runs", type=Path, default=ROOT / "runs", help="the folder with the run folders")
    args = p.parse_args()
    try:
        report(json.loads(args.config.read_text(encoding="utf-8")), args.runs, args.output)
    except Refused as e:
        sys.exit(f"refused: {e}")
    print(f"wrote {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
