"""Tests of side_effects.py:  tools/.venv-ref/Scripts/python tools/train/test_side_effects.py"""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

import side_effects as s

DOWN = "model.language_model.layers.{}.mlp.down_proj.weight"


def tiny() -> Qwen3_5ForConditionalGeneration:
    torch.manual_seed(0)
    text = dict(
        vocab_size=300, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16, tie_word_embeddings=True,
        layer_types=["linear_attention"] * 3 + ["full_attention"], bos_token_id=None, eos_token_id=0, pad_token_id=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32, num_position_embeddings=16)
    return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True))


class SideEffects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows keeps mapped files open
        cls.dir = Path(cls.tmp.name)
        cls.base = cls.dir / "base"
        tiny().to(torch.bfloat16).save_pretrained(cls.base)
        # The real file also has a part that transformers doesn't load.
        file = cls.base / "model.safetensors"
        cls.tensors = load_file(file) | {"mtp.fc.weight": torch.ones(4, 4, dtype=torch.bfloat16)}
        save_file(cls.tensors, file, metadata={"format": "pt"})
        cls.ids = torch.randint(0, 300, (3, 100))
        cls.saved = s.reference(cls.base, cls.ids, cls.dir / "work", "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def patch(self, file: str, what: dict, old_off: float = 0.0) -> Path:
        """what: tensor -> (positions, amount added)."""
        out = {}
        for name, (idx, add) in what.items():
            idx = torch.tensor(idx)
            old = self.tensors[name].flatten()[idx]
            new = (old.float() + torch.as_tensor(add)).bfloat16()
            out |= {f"{name}/idx": idx.to(torch.uint64), f"{name}/old": old + old_off, f"{name}/new": new}
        save_file(out, self.dir / file)
        return self.dir / file

    def folder(self, name: str, patch: Path) -> Path:
        """The same change as a whole model."""
        tensors = {k: v.clone() for k, v in self.tensors.items()}
        p = load_file(patch)
        for k in (k.removesuffix("/idx") for k in p if k.endswith("/idx")):
            tensors[k].view(-1)[p[f"{k}/idx"].long()] = p[f"{k}/new"]
        out = self.dir / name
        out.mkdir()
        (out / "config.json").write_bytes((self.base / "config.json").read_bytes())
        save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
        return out

    def move(self, model: Path) -> dict:
        return s.move(self.base, model, self.ids, self.saved, "cpu")

    def test_the_base_has_not_moved(self):
        r = self.move(self.base)
        self.assertEqual((r["kl"], r["same_likeliest_token"], r["kl_per_passage"]), (0.0, 1.0, [0.0] * 3))

    def test_kl_is_the_textbook_one(self):
        # Once in the middle, and once in the word table, which also gives the scores.
        for file, name in (("middle", DOWN.format(1)), ("table", s.WORD_TABLE)):
            patch = self.patch(file, {name: (list(range(0, 600)), 0.5)})
            r = self.move(patch)
            a, b = (s.load_model(self.base, p, "cpu")(input_ids=self.ids).logits.double().log_softmax(-1) for p in (None, patch))
            expected = torch.nn.functional.kl_div(b, a, log_target=True, reduction="sum") / self.ids.numel()
            self.assertGreater(r["kl"], 1e-6)
            self.assertAlmostEqual(r["kl"] / float(expected), 1, places=4)

    def test_patch_and_folder_are_the_same_model(self):
        patch = self.patch("p", {DOWN.format(0): ([1, 5, 77], 0.75), "mtp.fc.weight": ([3], 1.0)})
        folder = self.folder("f", patch)
        self.assertEqual(self.move(patch), self.move(folder))
        w = s.compare_weights(self.base, {"patch": patch, "folder": folder})
        self.assertAlmostEqual(w["folder"]["all"].pop("cosine"), 1)
        for r in w["folder"].values():
            r.pop("cosine", None)
        self.assertEqual(w["patch"], w["folder"])
        self.assertEqual(w["patch"]["mtp.fc.weight"]["size"], 1.0)

    def test_a_patch_for_another_base_is_refused(self):
        patch = self.patch("other", {DOWN.format(0): ([1], 1.0)}, old_off=0.5)
        with self.assertRaises(SystemExit):
            s.compare_weights(self.base, {"a": patch})
        with self.assertRaises(SystemExit):
            self.move(patch)

    def test_size_and_cosine_per_layer(self):
        # From 0, so that BF16 holds the changes exactly.
        for n in (0, 2):
            self.tensors[DOWN.format(n)].view(-1)[:10] = 0
        base = self.dir / "zeros"
        base.mkdir()
        save_file(self.tensors, base / "model.safetensors")
        hand = self.patch("hand", {DOWN.format(0): ([0, 1], [3.0, 4.0]), DOWN.format(2): ([4], 1.0)})
        same = self.patch("same", {DOWN.format(0): ([1, 7], [2.0, 0.0]), DOWN.format(2): ([4], -3.0)})
        away = self.patch("away", {DOWN.format(0): ([5], 1.0), DOWN.format(1): ([5], 1.0)})
        w = s.compare_weights(base, {"hand": hand, "same": same, "away": away})
        self.assertEqual((w["hand"]["layer 0"]["size"], w["hand"]["layer 0"]["largest"]), (5.0, 4.0))
        self.assertAlmostEqual(w["same"]["layer 0"]["cosine"], 0.8)
        self.assertAlmostEqual(w["same"]["layer 2"]["cosine"], -1)
        self.assertAlmostEqual(w["same"]["all"]["cosine"], (8 - 3) / (26 * 13) ** 0.5)
        self.assertEqual((w["away"]["layer 0"]["cosine"], w["away"]["layer 1"]["cosine"]), (0.0, None))

    def test_the_original_is_computed_once(self):
        before = self.saved.stat().st_mtime_ns
        self.assertEqual(s.reference(self.base, self.ids, self.dir / "work", "cpu"), self.saved)
        self.assertEqual(self.saved.stat().st_mtime_ns, before)
        self.assertNotEqual(s.reference(self.base, self.ids[:2], self.dir / "work", "cpu"), self.saved)

    def test_the_same_seed_draws_the_same_passages(self):
        a, b = s.draw(list(range(1050)), 4, 100), s.draw(list(range(1050)), 4, 100)
        self.assertEqual(a, b)
        self.assertEqual(len({p[0] for p in a}), 4)
        self.assertTrue(all(len(p) == 100 and p[0] % 100 == 0 for p in a))


if __name__ == "__main__":
    unittest.main()
