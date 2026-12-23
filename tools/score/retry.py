"""What asking the model again is worth: a question's answers in order, until two agree.

    tools/.venv-score/Scripts/python tools/score/retry.py <answers.jsonl> <key.jsonl> <out.jsonl>

Works on a finished maths run with several samples per question. The first two
answers that agree by math-verify win. If none agree, the first sample that has
an answer counts; if there is none, the question is wrong.

Writes one line per question, in the form of score.py: {"id", "sample", "final",
"whole"}. `sample` is always 0, because a question has only one result here.
`final` and `whole` are score.py's variants; each one chooses for itself.
Prints totals only, never an answer. The right answers are used only after the
choice is made.
"""

import functools
import json
import logging
import queue
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import score


# A worker looks at one question at a time, so its few answers are read only once.
@functools.lru_cache(maxsize=16)
def parsed(text: str) -> list:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse

    # The same rules as score.same_answer.
    look_for = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    return parse(text, look_for, parsing_timeout=None)


def ask(other: dict | str | None, text: str, variant: str) -> bool:
    """What a worker does. With a key: is this right? With another answer: do they
    agree? With None: is there an answer at all?"""
    if isinstance(other, dict):
        return score.check(other, text, variant)
    if variant == "final":
        text, other = score.final(text), other and score.final(other)
    if other is None:
        return text is not None and bool(parsed(text))
    from math_verify import verify

    # math-verify can depend on which of the two is called the right one.
    a, b = parsed(other), parsed(text)
    return verify(a, b, timeout_seconds=None) or verify(b, a, timeout_seconds=None)


class Worker(score.Worker):
    def __init__(self, check=ask, limit=score.LIMIT):
        super().__init__(check, limit)

    def start(self) -> None:
        """Loads math-verify first: on a busy computer that alone can take longer than one answer may."""
        super().start()
        self.pipe.send((None, r"$\boxed{1}$", "whole"))
        if not self.pipe.poll(300):
            sys.exit("math-verify doesn't start here")
        self.pipe.recv()


def choose(texts: list[str], agree, exists) -> tuple[int | None, int, str]:
    """Which answer counts, how many were read, and why."""
    found = []
    for i, text in enumerate(texts):
        if not exists(text):
            continue
        for j in found:
            if agree(texts[j], text):
                return j, i + 1, "two agreed"
        found.append(i)
    if found:
        return found[0], len(texts), "none agreed, the first one counted"
    return None, len(texts), "no answer"


def retry(answers: list[dict], keys: dict, worker=Worker) -> tuple[list[dict], dict, Counter]:
    """One line per question, the totals per variant, and what went wrong how often."""
    questions = {}
    for a in answers:
        questions.setdefault(a["id"], []).append(a)
    free, problems = queue.SimpleQueue(), Counter()
    workers = [worker() for _ in range(score.WORKERS)]
    for w in workers:
        free.put(w)

    def one(item: tuple[str, list[dict]]):
        id, samples = item
        samples = sorted(samples, key=lambda a: a["sample"])
        texts = [a["text"] for a in samples]
        line, counts, failed = {"id": id, "sample": 0}, {}, []
        w = free.get()
        try:
            for v in score.MATH:

                def run(other, text):
                    result, problem = w.run(other, text, v)
                    if problem:
                        failed.append(f"{v}, {problem}")
                    return bool(result)  # a failure: no answer, not agreeing, or wrong

                chosen, read, why = choose(texts, run, lambda text: run(None, text))
                line[v] = chosen is not None and run(keys[id], texts[chosen])
                counts[v] = Counter({why: 1, "right": int(line[v]), "answers": read, "tokens": sum(a["tokens"] for a in samples[:read])})
        finally:
            free.put(w)
        return line, counts, failed

    lines, totals = [], {v: Counter() for v in score.MATH}
    with ThreadPoolExecutor(score.WORKERS) as pool:
        for line, counts, failed in pool.map(one, questions.items()):
            lines.append(line)
            problems.update(failed)
            for v in score.MATH:
                totals[v].update(counts[v])
    for w in workers:
        w.stop()
    return lines, totals, problems


def main() -> None:
    logging.disable(logging.CRITICAL)
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    keys = {k["id"]: k for k in score.read(sys.argv[2])}
    # Only how many tokens there are, not which.
    answers = [{"id": a["id"], "sample": a["sample"], "text": a["text"], "tokens": len(a["tokens"])} for a in score.read(sys.argv[1])]
    if not answers:
        sys.exit("there are no answers")
    unknown = sum(a["id"] not in keys for a in answers)
    if unknown:
        sys.exit(f"{unknown} of {len(answers)} answers have no right answer to compare with")
    if any(keys[a["id"]]["kind"] != "math" for a in answers):
        sys.exit("only maths answers can be compared with each other")
    samples = {(a["id"], a["sample"]) for a in answers}
    each = Counter(id for id, _ in samples)
    if len(samples) != len(answers) or len(set(each.values())) != 1 or min(each.values()) < 2:
        sys.exit("every question needs the same number of answers, at least two, and each sample only once")
    score.self_test({"math"})
    lines, totals, problems = retry(answers, keys)
    with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)
    n = len(lines)
    print(f"one answer per question: {sum(a['tokens'] for a in answers) / len(answers):.0f} tokens on average")
    for v, t in totals.items():
        print(f"{v}: {t['right']} of {n} right; {t['answers']} answers read, {t['tokens']} tokens, {t['tokens'] / n:.0f} per question")
        for why in ("two agreed", "none agreed, the first one counted", "no answer"):
            print(f"{v}: {why}: {t[why]} of {n}")
    for problem, k in sorted(problems.items()):
        print(f"a check failed and counted as no ({problem}): {k}")


if __name__ == "__main__":
    main()
