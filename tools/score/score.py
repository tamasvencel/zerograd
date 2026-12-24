"""Checks a run's answers with the standard checkers. `zerograd score` calls it.

    tools/.venv-score/Scripts/python tools/score/score.py <answers.jsonl> <key.jsonl> <out.jsonl>

Maths answers are checked by math-verify, IFEval answers by Google's own code.
Writes one line per answer: {"id", "sample", "<variant>": true or false, ...}.
Prints counts only, never an answer.

Variants. Maths: `final` looks only at the text after </think>, `whole` at all
of it. The last \\boxed{} counts; boxes right next to each other, without $ around
them, count together as a list. That is math-verify's own rule, kept as it is.
IFEval: strict or loose checking, of the text after </think> or of all of it.
Every variant is checked on its own, so trouble with one can't spoil another.
"""

import functools
import json
import logging
import multiprocessing
import queue
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IFEVAL = Path(__file__).resolve().parents[2] / "third_party/ifeval"
LIMIT = 30  # seconds per answer and variant
WORKERS = 4
MATH = ["final", "whole"]
INSTRUCTIONS = ["strict_final", "loose_final", "strict_whole", "loose_whole"]
LOADING = 300  # seconds for loading a checker
# A right answer for each checker, as (key, text, variant). Checking it loads
# everything the checker needs, and shows that it works.
EXAMPLES = {
    "math": ({"kind": "math", "answer": "0.5"}, "Hmm.\n</think>\n\n\\boxed{\\frac{1}{2}}", "final"),
    "ifeval": (
        {
            "kind": "ifeval",
            "prompt": "Write.",
            "instruction_id_list": ["length_constraints:number_sentences", "language:response_language"],
            "kwargs": [{"relation": "at least", "num_sentences": 2}, {"language": "en"}],
        },
        "Hmm.\n</think>\n\nThis is the first sentence. This is another one.",
        "strict_final",
    ),
}


def final(text: str) -> str | None:
    """What comes after the thinking; None if the model never got there."""
    return text.rsplit("</think>", 1)[1].strip() if "</think>" in text else None


def same_answer(gold: str, text: str) -> bool:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    # Questions ask for \boxed{}, so that is looked for first. The time limits of
    # math-verify start a new process every time on Windows; Worker has its own.
    look_for = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    right = parse(f"\\boxed{{{gold}}}", look_for, parsing_timeout=None)
    if not right:
        raise ValueError("the right answer can't be read")
    return verify(right, parse(text, look_for, parsing_timeout=None), timeout_seconds=None)


@functools.cache  # once per process: workers inherit sys.path, but not the rest
def google():
    """Google's checker, set up."""
    import langdetect
    import nltk

    sys.path.insert(0, str(IFEVAL))
    nltk.data.path.insert(0, str(IFEVAL / "nltk_data"))
    langdetect.DetectorFactory.seed = 0  # otherwise it can answer differently each time
    from instruction_following_eval import evaluation_lib

    return evaluation_lib


def follows(key: dict, text: str, how: str) -> bool:
    lib = google()
    # Google's code picks a random letter for one question whose own isn't valid.
    # This way it is the same one for every answer and every model.
    random.seed(0)
    task = lib.InputExample(0, key["instruction_id_list"], key["prompt"], key["kwargs"])
    test = lib.test_instruction_following_strict if how == "strict" else lib.test_instruction_following_loose
    return test(task, {key["prompt"]: text}).follow_all_instructions


def variants(key: dict) -> list[str]:
    return {"math": MATH, "ifeval": INSTRUCTIONS}[key["kind"]]


def check(key: dict, text: str, variant: str) -> bool:
    """Right or wrong in one variant."""
    how, _, part = variant.rpartition("_")
    if part == "final":
        text = final(text)
        if text is None:
            return False
    return follows(key, text, how) if how else same_answer(key["answer"], text)


def serve(check, pipe) -> None:
    logging.disable(logging.CRITICAL)  # Google's code logs whole answers as errors
    while True:
        try:
            job = pipe.recv()
        except EOFError:
            return
        try:
            pipe.send((check(*job), None))
        except Exception as e:
            pipe.send((None, type(e).__name__))


class Worker:
    """Runs `check` in a process of its own, which is replaced when it hangs or crashes."""

    def __init__(self, check=check, limit=LIMIT, kinds=("math",)):
        self.check, self.limit, self.kinds, self.process = check, limit, kinds, None

    def start(self) -> None:
        """Loads the checkers first: on a busy computer that alone can take longer than one answer may."""
        self.pipe, theirs = multiprocessing.Pipe()
        self.process = multiprocessing.Process(target=serve, args=(self.check, theirs), daemon=True)
        self.process.start()
        theirs.close()
        for kind in self.kinds:
            try:
                self.pipe.send(EXAMPLES[kind])
                works = self.pipe.poll(LOADING) and self.pipe.recv()[0]
            except (EOFError, OSError):
                works = False
            if not works:
                sys.exit(f"the {kind} checker doesn't start")

    def stop(self) -> None:
        if self.process:
            self.process.kill()
            self.process.join()
            self.pipe.close()
            self.process = None

    def run(self, key: dict, text: str, variant: str) -> tuple[bool | None, str | None]:
        """The result, or None and what went wrong."""
        if self.process is None:
            self.start()
        try:
            self.pipe.send((key, text, variant))
            if self.pipe.poll(self.limit):
                return self.pipe.recv()
            problem = "too slow"
        except (EOFError, OSError):
            problem = "crashed"
        self.stop()
        return None, problem


def score(answers, keys: dict, worker=None) -> tuple[list[dict], Counter]:
    """One line per answer, in the same order, and how often what went wrong where."""
    worker = worker or functools.partial(Worker, kinds={keys[a["id"]]["kind"] for a in answers})
    free, problems = queue.SimpleQueue(), Counter()
    workers = [worker() for _ in range(WORKERS)]
    for w in workers:
        free.put(w)

    def one(answer: dict) -> tuple[dict, list[str]]:
        key = keys[answer["id"]]
        line, failed = {"id": answer["id"], "sample": answer["sample"]}, []
        w = free.get()
        try:
            for v in variants(key):
                right, problem = w.run(key, answer["text"], v)
                line[v] = bool(right)  # a failure counts as wrong
                if problem:
                    failed.append(f"{v}, {problem}")
        finally:
            free.put(w)
        return line, failed

    lines = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for line, failed in pool.map(one, answers):
            lines.append(line)
            problems.update(failed)
    for w in workers:
        w.stop()
    return lines, problems


def read(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def self_test(kinds: set) -> None:
    """Stops if a checker doesn't work here. Otherwise every answer would count as wrong."""
    for kind in kinds:
        if not check(*EXAMPLES[kind]):
            sys.exit(f"the {kind} checker doesn't work here")


def main() -> None:
    logging.disable(logging.CRITICAL)
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    keys = {k["id"]: k for k in read(sys.argv[2])}
    # Without the token ids, which are most of the file.
    answers = [{k: a[k] for k in ("id", "sample", "text")} for a in read(sys.argv[1])]
    unknown = sum(a["id"] not in keys for a in answers)
    if unknown:
        sys.exit(f"{unknown} of {len(answers)} answers have no right answer to compare with")
    self_test({keys[a["id"]]["kind"] for a in answers})
    lines, problems = score(answers, keys)
    with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)
    for problem, n in sorted(problems.items()):
        print(f"counted as wrong because the checker failed ({problem}): {n} of {len(lines)}")


if __name__ == "__main__":
    main()
