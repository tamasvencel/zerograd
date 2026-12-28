import json
import tempfile
import unittest
from pathlib import Path

import public_record as pr


def log(*outputs):
    lines, last = [], None
    for seq, output in enumerate(outputs, 1):
        entry = {"seq": seq, "args": ["answers"], "output": output, "exit": 0, "prev": last}
        lines.append(json.dumps(entry, ensure_ascii=False))
        last = pr.fingerprint(lines[-1].encode())
    return "\n".join(lines) + "\n"


class PublicLog(unittest.TestCase):
    def test_drops_the_output_and_keeps_the_chain(self):
        text = pr.public_log(log("a secret question", "second\u2028line"))
        self.assertNotIn("secret", text)
        first, second = map(json.loads, text.split("\n")[:-1])
        self.assertEqual(first["output_characters"], 17)
        self.assertEqual(second["prev"], first["line"])
        self.assertNotIn("output", first)

    def test_refuses_a_changed_log(self):
        with self.assertRaises(SystemExit):
            pr.public_log(log("one", "two").replace("one", "ten"))


class QuestionSets(unittest.TestCase):
    def test_lists_ids_but_no_text(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {
                "e1.jsonl": {"id": "gsm8k-train-1", "question": "How many apples?"},
                "k1.jsonl": {"id": "k1", "label": "x", "text": "Some text"},
                "damage.jsonl": {"id": "d01", "question": "Write a poem"},
            }
            for name, row in files.items():
                (Path(folder) / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
            text = pr.question_sets(Path(folder))
        found = json.loads(text)
        self.assertEqual(found["question_files"]["e1.jsonl"]["ids"], ["gsm8k-train-1"])
        self.assertEqual(list(found["text_files"]), ["k1.jsonl"])
        for hidden in ("apples", "Some text", "poem", "damage"):
            self.assertNotIn(hidden, text)


if __name__ == "__main__":
    unittest.main()
