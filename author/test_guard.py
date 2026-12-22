"""Tests of guard.py:  python author/test_guard.py"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GUARD = Path(__file__).with_name("guard.py")


class Guard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "edits").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def code(self, text, root=None):
        env = {**os.environ, "ZEROGRAD_ROOT": str(root or self.root)}
        return subprocess.run([sys.executable, "-I", str(GUARD)], input=text, env=env, capture_output=True, text=True).returncode

    def call(self, tool, **args):
        return self.code(json.dumps({"tool_name": tool, "tool_input": args}))

    def test_commands(self):
        for good in ["zerograd check edits/a.zg", "zerograd", "zerograd run show 20261222-1-x 2>&1",
                     'zerograd import "a b" --label external', "zerograd job make --max-minutes 5 generate base --problems p.jsonl",
                     "zerograd brief", "zerograd compare 20261222-1-generate-base 20261222-2-generate-16fe4690ef1b",
                     "zerograd mean-diff 20261222-1-record-base a.x b_y --at mlp_out --layer 0-23",
                     "zerograd similar 20261222-1-record-base/a_minus_b.residual.L15 layers.15.mlp.down_proj/col/7",
                     "zerograd inspect layers.15.mlp.down_proj --rows 0:3 --cols 5:9 --model 16fe4690ef1b",
                     "zerograd align r-1/v layers.15.mlp.up_proj --rows --top 40",
                     "zerograd contrib r-1 r-1/a_minus_b.residual.L15 a b --layer 3,15 --top 64", "zerograd lens r-1/v --top 50",
                     "zerograd pick --count 256 --seed 1 --from math --out edits/set1.jsonl", "zerograd score 20261222-1-generate-base",
                     "zerograd answers 20261222-1-generate-base math-train-algebra-5 --sample 1 --from 400 --tokens 1000",
                     "zerograd label r-1 --after-loop 1024", "zerograd job make record base --texts runs/r-1/texts.jsonl --layers 0-23",
                     "zerograd job make generate base --problems edits/set1.jsonl --parallel 16 --stop-loops"]:
            self.assertEqual(self.call("Bash", command=good), 0, good)
        for bad in ["cat a.zg", "git show HEAD:docs/x.md", "zerograd check a; cat b", "zerograd check a && ls", "zerograd check a | cat",
                    "zerograd check $(cat ../x)", "zerograd check `ls`", 'zerograd check "$(ls)"', "zerograd check a > b", "zerograd check a\ncat b",
                    "zerograd check < ../x", "zerograd2 x", "./zerograd x", "X=1 zerograd x", "zerograd check a &", "zerograd check a\\\n b", "", "zerograd check ~/x"]:
            self.assertEqual(self.call("Bash", command=bad), 2, bad)

    def test_files(self):
        edits = self.root / "edits"
        for tool in ("Read", "Write", "Edit"):
            self.assertEqual(self.call(tool, file_path=str(edits / "a.zg")), 0)
            for bad in [self.root / "docs/x.md", edits / "../docs/x.md", self.root / "edits2/a", "C:/Windows/win.ini", "/etc/passwd"]:
                self.assertEqual(self.call(tool, file_path=str(bad)), 2, bad)
            self.assertEqual(self.call(tool), 2)
        self.assertEqual(self.call("Glob", pattern="*.zg"), 0)
        self.assertEqual(self.call("Grep", pattern="a..b"), 0)
        self.assertEqual(self.call("Glob", pattern="../docs/*"), 2)
        self.assertEqual(self.call("Glob", pattern="*/../../docs/*"), 2)
        self.assertEqual(self.call("Glob", pattern=str(self.root / "docs/*")), 2)
        self.assertEqual(self.call("Grep", pattern="x", path=".."), 2)
        self.assertEqual(self.call("Grep", pattern="x", glob="../**"), 2)

    def test_everything_else_and_broken_input(self):
        for tool in ("PowerShell", "WebFetch", "WebSearch", "Agent", "mcp__x__y", "Skill"):
            self.assertEqual(self.call(tool, command="zerograd check a"), 2, tool)
        for text in ["", "{}", "[]", '{"tool_name":"Bash","tool_input":{}}', '{"tool_name":"Bash","tool_input":{"command":5}}']:
            self.assertEqual(self.code(text), 2, text)


if __name__ == "__main__":
    unittest.main()
