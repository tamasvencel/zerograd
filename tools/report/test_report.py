"""Tests of report.py, on made-up runs:  python tools/report/test_report.py"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import report

R, W, L, C = ("finished", True), ("finished", False), ("limit", False), ("cut", False)


class Report(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runs = Path(temporary.name)

    def make(self, name, answers, *, questions="q", scorer="s", variant="final", asked=None, release="m", **settings):
        """A run folder. `answers` has the (stop, right) of each question's answers; None is a missing one."""
        folder = self.runs / name
        folder.mkdir()
        lines, scores = [], []
        for id, given in answers.items():
            for sample, one in enumerate(given):
                if one:
                    lines.append({"id": id, "sample": sample, "tokens": [7] * (10 if one[0] == "finished" else 30), "stop": one[0]})
                    scores.append({"id": id, "sample": sample, variant: one[1]})
        data = "".join(json.dumps(x) + "\n" for x in lines).encode()
        (folder / "answers.jsonl").write_bytes(data)
        fingerprint = "sha256:" + hashlib.sha256(data).hexdigest()
        header = {"answers": fingerprint, "scorer": scorer, "key": "k", "notes": ""}
        (folder / "scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [header, *scores]))
        samples = max(map(len, answers.values()))
        record = {
            "id": name, "kind": "generate", "release": release, "llama_cpp": "x", "format": "f32",
            "settings": {"questions": asked or len(answers), "samples": samples, "stop_loops": None, **settings},
            "inputs": {"problems": questions}, "outputs": {"answers.jsonl": fingerprint}, "finished": "today",
        }  # fmt: skip
        (folder / "run.json").write_text(json.dumps(record))
        return folder

    def run_of(self, *args, **named):
        return report.read_run(self.make(*args, **named))

    def test_known_values(self):
        run = self.run_of("a", {"1": [R, R], "2": [W, L], "3": [C, C], "4": [R, W]})
        found = report.results(run)
        self.assertEqual(found["Right"].value, 3 / 8)
        self.assertEqual(found["Loops"].value, 3 / 8)
        self.assertEqual(found["Right among finished"].value, 3 / 5)
        self.assertEqual((run.stopped, run.limit, run.missing), (2, 1, 0))
        self.assertEqual((np.mean(run.lengths), np.mean(run.finished_lengths)), (17.5, 10))

    def test_the_interval_has_the_known_width(self):
        # 400 questions, half of them right: 1.96 * sqrt(0.25 / 400) = 4.9 points on each side.
        e = report.results(self.run_of("a", {str(i): [R if i % 2 else W] for i in range(400)}))["Right"]
        self.assertAlmostEqual(e.value - e.low, 0.049, delta=0.003)
        self.assertAlmostEqual(e.high - e.value, 0.049, delta=0.003)
        self.assertAlmostEqual(e.error, 0.025, delta=0.001)

    def test_questions_are_drawn_and_not_answers(self):
        # Four equal answers per question say no more than one.
        one = report.results(self.run_of("one", {str(i): [R if i % 2 else W] for i in range(100)}))
        four = report.results(self.run_of("four", {str(i): [R if i % 2 else W] * 4 for i in range(100)}))
        self.assertEqual(one["Right"], four["Right"])

    def test_missing_answers_count_as_wrong_and_as_loops(self):
        # Of question 2 one answer is missing, and of question 3 there is none at all.
        run = self.run_of("a", {"1": [R, R], "2": [R, None]}, asked=3)
        found = report.results(run)
        self.assertEqual(run.missing, 3)
        self.assertEqual(found["Right"].value, 3 / 6)
        self.assertEqual(found["Loops"].value, 3 / 6)
        self.assertEqual(found["Right among finished"].value, 1)

    def test_a_difference_pairs_by_question(self):
        # The same questions in another order. Paired, the difference is the same for every question.
        a = self.run_of("a", {str(i): [R, L] if i % 2 else [L, L] for i in range(50)})
        b = self.run_of("b", {str(i): [R, R] if i % 2 else [L, R] for i in reversed(range(50))})
        right = report.difference(a, b)[0]["Right"]
        for x in (right.value, right.low, right.high):
            self.assertAlmostEqual(x, 0.5)
        self.assertEqual(report.difference(b, a)[0]["Right"].value, -0.5)
        self.assertEqual(report.difference(a, b)[0]["Loops"].value, -0.5)

    def test_a_question_missing_from_one_run_still_pairs(self):
        a = self.run_of("a", {"1": [R], "2": [R], "3": [R]})
        b = self.run_of("b", {"1": [R], "3": [R]}, asked=3)
        self.assertAlmostEqual(report.difference(a, b)[0]["Right"].value, -1 / 3)

    def test_different_tests_are_refused(self):
        a = self.run_of("a", {"1": [R], "2": [R]})
        others = {
            "questions": self.run_of("b", {"1": [R], "2": [R]}, questions="other"),
            "the questions": self.run_of("c", {"1": [R], "3": [R]}),
            "samples": self.run_of("d", {"1": [R, R], "2": [R, R]}),
            "scoring": self.run_of("e", {"1": [R], "2": [R]}, scorer="other"),
            "temperature": self.run_of("f", {"1": [R], "2": [R]}, temperature=1),
        }
        for reason, b in others.items():
            with self.subTest(reason), self.assertRaisesRegex(report.Refused, reason):
                report.difference(a, b)

    def test_stopping_loops_early_may_differ_and_is_noted(self):
        a, b = self.run_of("a", {"1": [R]}), self.run_of("b", {"1": [C]}, stop_loops=[16, 2048, 0.9])
        self.assertEqual(len(report.difference(a, b)[1]), 1)

    def test_thinking_may_differ_and_is_noted(self):
        a, b = self.run_of("a", {"1": [R]}), self.run_of("b", {"1": [R]}, thinking=False)
        self.assertEqual(len(report.difference(a, b)[1]), 1)

    def test_changed_answers_are_refused(self):
        file = self.make("a", {"1": [R], "2": [L]}) / "answers.jsonl"
        file.write_bytes(file.read_bytes().replace(b"limit", b"finished"))
        with self.assertRaisesRegex(report.Refused, "was changed"):
            report.read_run(file.parent)

    def test_runs_of_one_name_must_be_one_model(self):
        self.make("a", {"1": [R]})
        self.make("b", {"1": [R]}, release="other")
        with self.assertRaisesRegex(report.Refused, "different models"):
            report.report({"models": {"Edit": {"X": "a", "Y": "b"}}}, self.runs, self.runs / "out")

    def test_no_finished_answer_gives_no_share_of_them(self):
        self.assertIsNone(report.results(self.run_of("a", {"1": [L], "2": [C]}))["Right among finished"])

    def test_the_whole_report_is_the_same_every_time(self):
        self.make("a", {str(i): [R, L] if i % 3 else [W, C] for i in range(30)})
        self.make("b", {str(i): [R, L] if i % 2 else [R, W] for i in range(30)})
        self.make("c", {str(i): [L] for i in range(9)}, variant="strict_final")
        config = {"models": {"Original": {"Maths": "a", "Other": "c"}, "Edit": {"Maths": "b"}}}
        out = [self.runs / "out1", self.runs / "out2"]
        for folder in out:
            report.report(config, self.runs, folder)
        names = sorted(p.name for p in out[0].iterdir())
        charts = ["difference-1-edit-minus-original", "loops", "right"]
        self.assertEqual(names, sorted([f"{c}.{e}" for c in charts for e in ("png", "svg")] + ["report.md"]))
        for name in names:
            self.assertEqual((out[0] / name).read_bytes(), (out[1] / name).read_bytes(), name)
        text = (out[0] / "report.md").read_text(encoding="utf-8")
        self.assertIn("### Edit minus Original", text)
        self.assertIn("loops, Original on Other", text)


if __name__ == "__main__":
    unittest.main()
