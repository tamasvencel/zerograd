"""Tests of score.py:  tools/.venv-score/Scripts/python tools/score/test_score.py"""

import functools
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import score


def every(key: dict, text: str) -> dict:
    return {v: score.check(key, text, v) for v in score.variants(key)}


def math(gold: str, text: str) -> dict:
    return every({"kind": "math", "answer": gold}, text)


def boxed(answer: str) -> str:
    return f"Thinking.\n</think>\n\nThe answer is $\\boxed{{{answer}}}$."


def fake_check(key: dict, text: str, variant: str) -> bool:
    if variant == "final":
        return text != "both wrong"
    if text == "hang":
        time.sleep(60)
    if text == "crash":
        os._exit(3)
    if text == "error":
        raise RecursionError
    return True


class FastWorker(score.Worker):
    def __init__(self):
        super().__init__(fake_check, limit=5)


@functools.cache  # once per process, like loading a checker
def load() -> None:
    time.sleep(6)


def loads_slowly(key: dict, text: str, variant: str) -> bool:
    load()
    return True


def never_right(key: dict, text: str, variant: str) -> bool:
    return False


class Score(unittest.TestCase):
    def test_loading_the_checker_does_not_count_for_the_limit(self):
        w = score.Worker(loads_slowly, limit=4)
        self.addCleanup(w.stop)
        self.assertEqual(w.run({"kind": "math"}, "ok", "final"), (True, None))

    def test_a_checker_that_does_not_start_ends_the_scoring(self):
        w = score.Worker(never_right)
        self.addCleanup(w.stop)
        with self.assertRaises(SystemExit):
            w.run({"kind": "math"}, "ok", "final")

    def test_equal_answers_count(self):
        for gold, answer in [
            (r"\frac{1}{2}", "0.5"), ("1234", "1,234"), ("3", "x=3"), (r"\text{Evelyn}", r"\text{Evelyn}"),
            (r"(3, \frac{\pi}{2})", r"\left(3,\frac{\pi}{2}\right)"), ("2x+1", "1 + 2x"), ("-5", "-5.0"),
        ]:
            self.assertEqual(math(gold, boxed(answer)), {"final": True, "whole": True}, (gold, answer))
        for gold, answer in [("3", "4"), (r"\frac{1}{2}", "2"), ("(1,2)", "(2,1)"), (r"\text{Evelyn}", r"\text{Carla}")]:
            self.assertEqual(math(gold, boxed(answer)), {"final": False, "whole": False}, (gold, answer))

    def test_the_last_boxed_answer_counts(self):
        self.assertTrue(math("7", boxed("5") + "\nNo, wait: the final answer is $\\boxed{7}$. I hope it is correct.")["final"])
        self.assertFalse(math("5", boxed("5") + "\nNo, wait: $\\boxed{7}$, and not 5.")["final"])

    def test_neighbouring_boxes_are_a_list(self):
        # math-verify's own rule: right for "x = 1 and y = 2", strict for "5? No, 7".
        done = "Hm.\n</think>\n\n"
        self.assertFalse(math("7", done + r"So \boxed{5}? No, wait, it is \boxed{7}")["final"])
        self.assertTrue(math("7", done + r"So $\boxed{5}$? No, wait, it is $\boxed{7}$")["final"])
        self.assertTrue(math("1,2", done + r"$x=\boxed{1}$ and $y=\boxed{2}$")["final"])

    def test_thinking_is_not_the_answer(self):
        text = r"So it is \boxed{7}." + "\n</think>\n\nI don't know."
        self.assertEqual(math("7", text), {"final": False, "whole": True})

    def test_unfinished_is_wrong_in_final(self):
        self.assertEqual(math("7", r"So it is \boxed{7}. Wait, let me check. Wait,"), {"final": False, "whole": True})
        self.assertEqual(math("7", ""), {"final": False, "whole": False})

    def test_trouble_in_one_variant_stays_there(self):
        texts = ["ok", "hang", "ok", "crash", "error"] + ["ok"] * 10
        answers = [{"id": str(i), "sample": 0, "text": t} for i, t in enumerate(texts)]
        lines, problems = score.score(answers, {str(i): {"kind": "math"} for i in range(len(texts))}, FastWorker)
        self.assertEqual([l["whole"] for l in lines], [t == "ok" for t in texts])
        self.assertTrue(all(l["final"] for l in lines))
        self.assertEqual([l["id"] for l in lines], [a["id"] for a in answers])
        self.assertEqual(problems, {"whole, too slow": 1, "whole, crashed": 1, "whole, RecursionError": 1})

    def test_ifeval_matches_google(self):
        cases = [
            (["punctuation:no_comma"], [{}], "No commas here.", "One, two."),
            (["change_case:english_lowercase"], [{}], "all of this text is in lower case letters.", "Not This Text."),
            (["length_constraints:number_sentences", "startend:quotation"], [{"relation": "at least", "num_sentences": 2}, {}],
             '"First one. Second one. Third one."', '"Only one."'),
        ]
        for ids, kwargs, good, bad in cases:
            key = {"kind": "ifeval", "prompt": "Write something.", "instruction_id_list": ids, "kwargs": kwargs}
            right = every(key, f"Hmm, let me think.\n</think>\n\n{good}")
            self.assertTrue(right["strict_final"] and right["loose_final"], ids)
            self.assertFalse(right["strict_whole"], ids)
            wrong = every(key, f"Hmm.\n</think>\n\n{bad}")
            self.assertFalse(wrong["strict_final"] or wrong["loose_final"], ids)
            self.assertFalse(score.check(key, good, "strict_final"), "never finished thinking")

    def test_the_same_answer_gets_the_same_score(self):
        # "#" is not a letter, and then Google's code picks one at random.
        key = {"kind": "ifeval", "prompt": "Write.", "instruction_id_list": ["keywords:letter_frequency"],
               "kwargs": [{"letter": "#", "let_frequency": 1, "let_relation": "at least"}]}
        results = [every(key, "Hm.\n</think>\n\nabcdefghijklm") for _ in range(30)]
        self.assertTrue(all(r == results[0] for r in results))

    def test_the_whole_script(self):
        # Counting sentences needs data that every worker has to find by itself.
        key = {"id": "s", "kind": "ifeval", "prompt": "Write.", "instruction_id_list": ["length_constraints:number_sentences"],
               "kwargs": [{"relation": "at least", "num_sentences": 2}]}
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder) / name) for name in ("answers", "key", "out")]
            done = "Hm.\n</think>\n\n"
            answers = [{"id": "s", "sample": i, "text": done + ("One. Two is here." if i % 2 else "One is here."), "tokens": []} for i in range(8)]
            answers.append({"id": "m", "sample": 0, "text": done + r"\boxed{4}", "tokens": []})
            Path(paths[0]).write_text("".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8")
            Path(paths[1]).write_text(json.dumps(key) + "\n" + json.dumps({"id": "m", "kind": "math", "answer": "4"}) + "\n", encoding="utf-8")
            r = subprocess.run([sys.executable, score.__file__, *paths], capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stdout), (0, ""), r.stderr)
            lines = [json.loads(line) for line in Path(paths[2]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual([l["strict_final"] for l in lines[:8]], [False, True] * 4)
        self.assertTrue(lines[8]["final"])

    def test_no_answer_is_printed(self):
        key = {"id": "l", "kind": "ifeval", "prompt": "Write.", "instruction_id_list": ["language:response_language"], "kwargs": [{"language": "hi"}]}
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder) / name) for name in ("answers", "key", "out")]
            Path(paths[0]).write_text(json.dumps({"id": "l", "sample": 0, "text": "987 654 321", "tokens": []}) + "\n", encoding="utf-8")
            Path(paths[1]).write_text(json.dumps(key) + "\n", encoding="utf-8")
            r = subprocess.run([sys.executable, score.__file__, *paths], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "", ""))

    def test_googles_own_tests_pass(self):
        code = (
            "import nltk, langdetect, sys; langdetect.DetectorFactory.seed = 0;"
            f"nltk.data.path.insert(0, {str(score.IFEVAL / 'nltk_data')!r});"
            "from absl.testing import absltest;"
            "from instruction_following_eval.instructions_test import *; absltest.main()"
        )
        env = os.environ | {"PYTHONPATH": str(score.IFEVAL)}
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertNotIn("Ran 0 tests", r.stderr)


if __name__ == "__main__":
    unittest.main()
