"""Tests of retry.py:  tools/.venv-score/Scripts/python tools/score/test_retry.py"""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import retry

NEVER_DONE = r"So it is \boxed{7}. Wait, let me check. Wait,"


def boxed(answer: str) -> str:
    return f"Thinking.\n</think>\n\nThe answer is $\\boxed{{{answer}}}$."


def answers(*texts: str, id: str = "q") -> list[dict]:
    return [{"id": id, "sample": i, "text": t, "tokens": 10**i} for i, t in enumerate(texts)]


def one(gold: str, *texts: str) -> tuple[dict, dict]:
    lines, totals, problems = retry.retry(answers(*texts), {"q": {"kind": "math", "answer": gold}})
    assert not problems, problems
    return lines[0], totals


def slow(other, text, variant) -> bool:
    if other is None and text == "hang":
        time.sleep(60)
    return retry.ask(other, text, variant)


class SlowWorker(retry.Worker):
    def __init__(self):
        super().__init__(slow, limit=8)


class Retry(unittest.TestCase):
    def test_the_first_two_that_agree_win(self):
        line, totals = one("0.5", boxed("3"), boxed(r"\frac{1}{2}"), boxed("0.5"), boxed("3"))
        self.assertEqual(line, {"id": "q", "sample": 0, "final": True, "whole": True})
        self.assertEqual((totals["final"]["answers"], totals["final"]["tokens"]), (3, 111))
        # Two wrong ones that agree win too, although a right one came first.
        line, totals = one("5", boxed("5"), boxed("3"), boxed("3"), boxed("5"))
        self.assertFalse(line["final"])
        self.assertEqual(totals["final"]["two agreed"], 1)

    def test_two_that_agree_at_once_need_no_more(self):
        _, totals = one("3", boxed("3"), boxed("3.0"), boxed("4"), boxed("4"))
        self.assertEqual((totals["final"]["answers"], totals["final"]["tokens"]), (2, 11))

    def test_without_two_that_agree_the_first_answer_counts(self):
        line, totals = one("1", NEVER_DONE, boxed("1"), boxed("2"), boxed("3"))
        self.assertTrue(line["final"])
        self.assertEqual((totals["final"]["none agreed, the first one counted"], totals["final"]["tokens"]), (1, 1111))
        # `whole` also sees the box in the unfinished answer, so it chooses that one.
        self.assertFalse(line["whole"])

    def test_no_answer_counts_as_wrong(self):
        line, totals = one("7", *[NEVER_DONE] * 4)
        self.assertEqual((line["final"], line["whole"]), (False, True))
        self.assertEqual((totals["final"]["no answer"], totals["final"]["right"], totals["final"]["answers"]), (1, 0, 4))
        line, _ = one("7", *["Hm.\n</think>\n\nI don't know."] * 4)
        self.assertEqual((line["final"], line["whole"]), (False, False))

    def test_agreeing_does_not_depend_on_the_order(self):
        texts = [boxed("(1,2)"), boxed("1 < x < 2"), boxed("x=3"), boxed("3")]
        for a in texts:
            for b in texts:
                self.assertEqual(retry.ask(a, b, "final"), retry.ask(b, a, "final"), (a, b))

    def test_samples_go_by_number_and_questions_stay_apart(self):
        mixed = answers(boxed("1"), boxed("2"), boxed("2"), id="a")[::-1] + answers(boxed("1"), boxed("1"), boxed("2"), id="b")
        lines, totals, _ = retry.retry(mixed, {"a": {"kind": "math", "answer": "2"}, "b": {"kind": "math", "answer": "1"}})
        self.assertEqual([(l["id"], l["final"]) for l in lines], [("a", True), ("b", True)])
        self.assertEqual(totals["final"]["tokens"], 111 + 11)

    def test_a_check_that_hangs_is_counted(self):
        lines, _, problems = retry.retry(answers("hang", boxed("1"), boxed("1")), {"q": {"kind": "math", "answer": "1"}}, SlowWorker)
        self.assertTrue(lines[0]["final"] and lines[0]["whole"])
        self.assertEqual(problems, {"final, too slow": 1, "whole, too slow": 1})

    def script(self, rows: list[dict], keys: list[dict]):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("answers", "key", "out")]
            for path, content in zip(paths, (rows, keys)):
                path.write_text("".join(json.dumps(x) + "\n" for x in content), encoding="utf-8")
            r = subprocess.run([sys.executable, retry.__file__, *map(str, paths)], capture_output=True, text=True)
            return r, paths[2].read_text(encoding="utf-8") if paths[2].exists() else None

    def test_the_whole_script_prints_totals_only(self):
        rows = [a | {"tokens": [7] * a["tokens"]} for a in answers(boxed("98765"), boxed("98765"), boxed("4"))]
        key = {"id": "q", "kind": "math", "answer": "98765"}
        r, out = self.script(rows, [key])
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual(json.loads(out), {"id": "q", "sample": 0, "final": True, "whole": True})
        self.assertIn("final: 1 of 1 right; 2 answers read, 11 tokens, 11 per question", r.stdout)
        self.assertNotIn("98765", r.stdout)

    def test_runs_that_do_not_fit_are_refused(self):
        rows = [a | {"tokens": []} for a in answers(boxed("1"), boxed("1"))]
        key = {"id": "q", "kind": "math", "answer": "1"}
        for bad_rows, bad_key in [(rows[:1], key), (rows + rows[:1], key), ([], key), (rows, key | {"id": "other"}), (rows, key | {"kind": "ifeval"})]:
            r, out = self.script(bad_rows, [bad_key])
            self.assertEqual((r.returncode, out), (1, None))


if __name__ == "__main__":
    unittest.main()
