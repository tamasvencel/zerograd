"""python -m unittest test_fit, in this folder, with numpy installed."""
import contextlib, io, json, tempfile, unittest
from pathlib import Path

import numpy as np

import fit

WORDS, DOWN, NORM = fit.WORDS, fit.TEXT + "layers.0.mlp.down_proj.weight", fit.TEXT + "layers.0.linear_attn.norm.weight"
MTP, EYE = "mtp.fc.weight", fit.VISION + "x.weight"


def save(folder: Path, tensors: dict, name="model.safetensors"):
    folder.mkdir(exist_ok=True)
    header, data = {}, b""
    for key, (kind, x) in tensors.items():
        raw = x.tobytes()
        header[key] = {"dtype": kind, "shape": list(x.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    (folder / name).write_bytes(len(head).to_bytes(8, "little") + head + data)


class Fit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        r = np.random.default_rng(1)
        make = lambda *s: fit.to_bf16(r.normal(0, 0.02, s).astype("<f4").reshape(-1)).reshape(s)
        self.base = {WORDS: ("BF16", make(50, 8)), DOWN: ("BF16", make(8, 30)), NORM: ("F32", r.normal(0, 1, 8).astype("<f4")),
                     MTP: ("BF16", make(8, 8)), EYE: ("BF16", make(4, 4))}
        save(self.dir / "base", self.base)
        self.edited = dict(self.base)
        x = self.base[DOWN][1].copy()
        x[:, 3] ^= 0x8000  # the other sign
        self.edited[DOWN] = ("BF16", x)

    def run_fit(self, theirs):
        if theirs is not None:
            save(self.dir / "theirs", theirs)
        out = self.dir / f"out{len(list(self.dir.iterdir()))}"
        with contextlib.redirect_stdout(io.StringIO()):
            count = fit.fit(self.dir / "base", self.dir / "theirs", out)
        return count, fit.read(out)

    def check(self, theirs):
        count, found = self.run_fit(theirs)
        self.assertEqual(count["changed"], 8)
        self.assertEqual(count["rounded"], 0)
        self.assertEqual(list(found), list(self.base))
        for name, (kind, x) in self.edited.items():
            self.assertEqual((found[name].kind, found[name].shape), (kind, list(x.shape)))
            np.testing.assert_array_equal(fit.bits(np.array(found[name].data)), fit.bits(x.reshape(-1)))
        return count

    def saved_as(self, wanted):
        return {n: (wanted, fit.to(x.reshape(-1), k, wanted).reshape(x.shape)) for n, (k, x) in self.edited.items()}

    def test_an_exact_copy_stays_the_same(self):
        self.check(self.edited)

    def test_other_formats_change_nothing_else(self):
        for kind in ("F32", "F16", "BF16"):
            with self.subTest(kind):
                self.check(self.saved_as(kind))

    def test_left_out_and_renamed_tensors(self):
        theirs = {n.replace(fit.TEXT, "model."): t for n, t in self.edited.items() if n != MTP}
        count = self.check(theirs)
        self.assertEqual((count["renamed"], count["filled in from our base"]), (3, 1))

    def test_a_separate_word_table_must_be_the_same(self):
        self.check(self.edited | {fit.OUTPUT: self.edited[WORDS]})
        other = self.edited[WORDS][1].copy()
        other[0, 0] ^= 1
        with self.assertRaises(SystemExit):
            self.run_fit(self.edited | {fit.OUTPUT: ("BF16", other)})

    def test_several_files(self):
        items = list(self.edited.items())
        save(self.dir / "theirs", dict(items[:2]), "a.safetensors")
        save(self.dir / "theirs", dict(items[2:]), "b.safetensors")
        self.check(None)

    def test_rounded_weights_are_counted(self):
        theirs = self.saved_as("F32")
        x = theirs[DOWN][1].copy()
        x[0, 5] = np.float32(0.0123456789)
        count, _ = self.run_fit(theirs | {DOWN: ("F32", x)})
        self.assertEqual((count["changed"], count["rounded"]), (9, 1))

    def test_other_models_are_refused(self):
        without = {n: t for n, t in self.edited.items() if n != DOWN}
        shape = self.edited | {DOWN: ("BF16", self.edited[DOWN][1].T.copy())}
        norm = self.edited | {NORM: ("BF16", fit.to_bf16(self.base[NORM][1] * 2))}
        for theirs in (without, shape, norm, self.edited | {"more.weight": self.edited[MTP]}):
            with self.assertRaises(SystemExit):
                self.run_fit(theirs)
        self.assertEqual([p for p in self.dir.glob("out*")], [])


if __name__ == "__main__":
    unittest.main()
