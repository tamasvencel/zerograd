"""Tests of train.py:  tools/.venv-ref/Scripts/python tools/train/test_train.py

They use a tiny random model with the same kinds of layers, on the CPU."""

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

import train

torch.set_num_threads(1)  # the model is so small that more threads only wait for each other
LAYER = "model.language_model.layers."
DOWN = LAYER + "0.mlp.down_proj.weight"  # 32 x 48
OUT = LAYER + "1.linear_attn.out_proj.weight"  # 32 x 32
CONV = LAYER + "0.linear_attn.conv1d.weight"
QUERY = LAYER + "3.self_attn.q_proj.weight"
WORDS = "model.language_model.embed_tokens.weight"


def make_base(folder):
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_end|>", "<|endoftext|>", "</think>"])  # 256, 257 and 258
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(folder)
    text = {"vocab_size": 259, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 4, "linear_num_value_heads": 4,
            "tie_word_embeddings": True, "pad_token_id": None, "initializer_range": 0.2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "mrope_interleaved": True}}
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": 32, "num_position_embeddings": 16}
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True))
    model.to(torch.bfloat16).save_pretrained(folder)


def make_examples(path, questions=12):
    random = torch.Generator().manual_seed(1)
    lines = []
    for q in range(questions):
        for sample in range(2):
            answer = torch.randint(0, 256, (70 + 3 * q,), generator=random).tolist()
            for kind, reject in (("loop", answer[5]), ("right", None)):
                lines.append({"id": f"made-up-{q}", "sample": sample + (10 if kind == "right" else 0), "kind": kind,
                              "prompt": f"Question {q}?", "answer": answer, "reject": reject})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name)
        cls.base = cls.dir / "base"
        make_base(cls.base)
        cls.weights = load_file(cls.base / "model.safetensors")
        make_examples(cls.dir / "examples.jsonl")
        (cls.dir / "places").mkdir()
        random = torch.Generator().manual_seed(2)
        places = {f"{n}/idx": torch.randperm(cls.weights[n].numel(), generator=random)[:200].sort().values.to(torch.uint64) for n in (DOWN, CONV, QUERY, WORDS)}
        save_file(places, cls.dir / "places/some.safetensors")
        columns = {DOWN: [3, 7, 40], OUT: [0, 31]}
        save_file({f"{n}/idx": torch.tensor([r * cls.weights[n].shape[1] + c for r in range(32) for c in cs], dtype=torch.uint64) for n, cs in columns.items()},
                  cls.dir / "places/columns.safetensors")
        targets = [{"tensor": n, "columns": cs} for n, cs in columns.items()]
        for op in ("remove", "add"):
            (cls.dir / f"places/{op}.json").write_text(json.dumps([{"op": op, "targets": targets}]))
        one = {"places": "places/some.safetensors", "way": "loop-start", "learning_rate": 0.003, "seed": 1, "form": "free", "groups": None}
        direction = {**one, "places": "places/columns.safetensors", "form": "direction", "learning_rate": 0.03}
        cls.list = [{"name": "loop", **one}, {"name": "right", **one, "way": "right-answers"}, {"name": "tiny", **one, "learning_rate": 1e-6},
                    {"name": "remove", **direction, "groups": "places/remove.json"}, {"name": "add", **direction, "groups": "places/add.json"}]
        (cls.dir / "trainings.json").write_text(json.dumps(cls.list))

    def run_training(self, name, out, deadline=None, limit=3, examples="examples.jsonl", shared=None):
        out = self.dir / out
        args = ["--base", self.base, "--examples", self.dir / examples, "--list", self.dir / "trainings.json", "--name", name,
                "--out", out, "--device", "cpu", "--deadline", deadline or time.time() + 3600]
        with contextlib.redirect_stdout(io.StringIO()):
            code = train.main([str(a) for a in args + (["--limit-steps", limit] if limit else []) + (["--shared", self.dir / shared] if shared else [])])
        return code, out / f"{name}.safetensors", out / f"{name}.json"

    def loaded(self, places="some", form="free", groups=None):
        model = train.load_model(self.base, "cpu")
        return model, train.Changes(model, self.base, self.dir / f"places/{places}.safetensors", form, groups)

    def trained(self, name, out):
        code, patch, log = self.run_training(name, out)
        self.assertEqual(code, 0)
        return load_file(patch), json.loads(log.read_text(encoding="utf-8"))

    def test_only_listed_weights_change(self):
        places = load_file(self.dir / "places/some.safetensors")
        for name in ("loop", "right"):
            patch, log = self.trained(name, "listed")
            tensors = {k.rsplit("/", 1)[0] for k in patch}
            self.assertEqual(tensors, {DOWN, CONV, QUERY, WORDS})
            for t in tensors:
                idx = patch[f"{t}/idx"].to(torch.int64)
                self.assertTrue(torch.isin(idx, places[f"{t}/idx"].to(torch.int64)).all())
                self.assertTrue((idx[1:] > idx[:-1]).all())
                self.assertTrue(torch.equal(patch[f"{t}/old"], self.weights[t].flatten()[idx]))
                self.assertFalse((patch[f"{t}/new"] == patch[f"{t}/old"]).any())
            self.assertEqual(sum(len(patch[f"{t}/idx"]) for t in tensors), log["weights"]["changed"])
        # The model's own tensors stay as they were while training.
        model, changes = self.loaded()
        before = {n: p.clone() for n, p in model.named_parameters()}
        optimizer = torch.optim.Adam(changes.trained.values(), lr=0.1)
        model.lm_head(train.last_state(model, list(range(80)))).logsumexp(0).backward()
        optimizer.step()
        self.assertTrue(all(torch.equal(before[n], p) and p.grad is None for n, p in model.named_parameters()))
        self.assertTrue(all((x != 0).any() for x in changes.trained.values()))

    def test_a_change_of_zero_gives_the_original_scores(self):
        ids = list(range(100, 230))
        for places, form, groups in (("some", "free", None), ("columns", "direction", "remove"), ("columns", "direction", "add")):
            model, changes = self.loaded(places, form, groups and self.dir / f"places/{groups}.json")
            changed = model.lm_head(train.last_state(model, ids))
            changes.mode = "original"
            self.assertTrue(torch.equal(changed, model.lm_head(train.last_state(model, ids))))
            plain = train.load_model(self.base, "cpu")
            self.assertTrue(torch.equal(changed, plain.lm_head(train.last_state(plain, ids))))
            self.assertEqual(changes.patch()[0], {})

    def test_one_direction_stays_one_direction(self):
        for op in ("remove", "add"):
            patch, log = self.trained(op, "direction")
            self.assertEqual({k.rsplit("/", 1)[0] for k in patch}, {DOWN, OUT})
            self.assertEqual(set(log["strengths"]), {"strength 0.0", "strength 0.1"})
            self.assertTrue(all(log["strengths"].values()))
            groups = self.dir / f"places/{op}.json"
            _, changes = self.loaded("columns", "direction", groups)
            with torch.no_grad():
                changes.trained["strength 0.0"].fill_(0.7 / 32**0.5)
                changes.trained["strength 0.1"].fill_(-0.2 / 32**0.5)
            self.assertAlmostEqual(float(changes.strength("strength 0.0").detach()), 0.7, places=6)
            moved = {n: (changes.values(n) - changes.old[n]).view(32, -1).detach() for n in (DOWN, OUT)}
            u, s, _ = torch.linalg.svd(torch.cat(list(moved.values()), 1))
            self.assertLess(float(s[1] / s[0]), 1e-5)
            v = changes.trained["direction 0"].detach()
            self.assertGreater(float((u[:, 0] @ v / v.norm()).abs()), 0.99999)
            w, unit = changes.old[DOWN].view(32, -1), v / v.norm()
            wanted = -0.7 * torch.outer(unit, unit @ w) if op == "remove" else 0.7 * unit[:, None].expand(-1, 3)
            self.assertTrue(torch.allclose(moved[DOWN], wanted, atol=1e-6))

    def test_a_direction_moves_as_far_as_free_weights(self):
        moved = {}
        for form in ("free", "direction"):
            model, changes = self.loaded("columns", form, self.dir / "places/add.json")
            optimizer = torch.optim.Adam(changes.trained.values(), lr=0.001)
            model.lm_head(train.last_state(model, list(range(80)))).logsumexp(0).backward()
            optimizer.step()
            moved[form] = (changes.values(DOWN) - changes.old[DOWN]).view(32, -1).norm(dim=0).detach()
        ratio = moved["direction"] / moved["free"]
        self.assertTrue(((ratio > 0.5) & (ratio < 2)).all(), ratio)

    def test_right_answers_end_with_one_end_token(self):
        file = self.dir / "ends.jsonl"
        answers = [[1, 2], [1, 2, 256], [1, 2, 257]]
        file.write_text("".join(json.dumps({"id": str(i), "sample": 0, "kind": "right", "prompt": "?", "answer": a, "reject": None}) + "\n" for i, a in enumerate(answers)))
        read, _ = train.read_examples(file, "right-answers", train.AutoTokenizer.from_pretrained(self.base))
        self.assertEqual([e["answer"] for e in read.values()], [[1, 2, 256], [1, 2, 256], [1, 2, 257]])
        self.assertTrue(all(e["tokens"][-len(e["answer"]):] == e["answer"] for e in read.values()))

    def test_the_original_is_asked_once_for_all_trainings(self):
        look, asked = train.look_at_original, []

        def counting(model, changes, tokenizer, example):
            asked.append(example["id"])
            return look(model, changes, tokenizer, example)

        train.look_at_original = counting
        try:
            alone = self.run_training("loop", "alone")[1].read_bytes()
            once = len(asked)
            self.assertEqual(self.run_training("loop", "together", shared="shared")[1].read_bytes(), alone)
            self.assertEqual(len(asked), 2 * once)
            for name in ("tiny", "remove"):
                self.assertEqual(self.run_training(name, "together", shared="shared")[0], 0)
            # Same seed, so the same loops: at most the longest one is asked again, to try the memory.
            self.assertLessEqual(len(asked), 2 * once + 2)
            # What another set of examples left there isn't used.
            other = self.dir / "shared/other.pt"
            torch.save({"about": {"examples_file": "x", "train_py": "y"}, "originals": {k: {} for k in ("q0/0", "q1/0", "q2/0")}}, other)
            self.assertEqual(self.run_training("loop", "again", shared="shared")[1].read_bytes(), alone)
        finally:
            train.look_at_original = look

    def test_a_stopped_training_goes_on_the_same(self):
        for name in ("loop", "right", "remove"):
            _, patch, log = self.run_training(name, "whole")
            check = train.Clock.check
            asked, codes = 0, []

            def stop_often(clock):
                nonlocal asked
                asked += 1
                if asked % 40 == 0:  # in the middle of whatever it is doing
                    raise train.OutOfTime
                check(clock)

            train.Clock.check = stop_often
            try:
                while not codes or codes[-1] == 3:
                    codes.append(self.run_training(name, "stopped")[0])
                    self.assertEqual((self.dir / f"stopped/{name}.state.pt").exists(), codes[-1] == 3)
                    self.assertLess(len(codes), 20)
            finally:
                train.Clock.check = check
            if name != "right":
                self.assertIn(3, codes)
            self.assertEqual((self.dir / f"stopped/{name}.safetensors").read_bytes(), patch.read_bytes())
            a, b = (json.loads(p.read_text()) for p in (log, self.dir / f"stopped/{name}.json"))
            self.assertEqual([x["goal"] for x in a["steps"]], [x["goal"] for x in b["steps"]])
            self.assertEqual((a["held_out"], a["rounded"]), (b["held_out"], b["rounded"]))
            self.assertEqual(b["sessions"], len(codes))

    def test_the_deadline_stops_it_and_saves(self):
        code, patch, _ = self.run_training("loop", "late", deadline=time.time() - 1)
        self.assertEqual((code, patch.exists(), (self.dir / "late/loop.state.pt").exists()), (3, False, True))

    def test_rounding_gives_the_values_in_the_patch(self):
        model, changes = self.loaded()
        with torch.no_grad():
            for x in changes.trained.values():
                x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(3)) * 1e-3)
        patch, count = changes.patch()
        self.assertGreater(count["lost_in_rounding"], 0)
        self.assertEqual(count["changed"] + count["lost_in_rounding"], count["allowed"])
        changes.mode = "rounded"
        ids = list(range(90))
        ours = model.lm_head(train.last_state(model, ids))
        # The base file with the patch written into it, loaded like any other model.
        weights = {n: w.clone() for n, w in self.weights.items()}
        for t in {k.rsplit("/", 1)[0] for k in patch}:
            idx = patch[f"{t}/idx"].to(torch.int64)
            weights[t].view(-1)[idx] = patch[f"{t}/new"]
            self.assertTrue(torch.equal(patch[f"{t}/new"], changes.values(t).detach().to(torch.bfloat16)[torch.isin(changes.idx[t], idx)]))
        folder = self.dir / "patched"
        folder.mkdir()
        for f in self.base.iterdir():
            (folder / f.name).write_bytes(f.read_bytes())
        save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        patched = train.load_model(folder, "cpu")
        self.assertTrue(torch.equal(ours, patched.lm_head(train.last_state(patched, ids))))

    def test_the_goal_after_rounding_is_reported(self):
        _, log = self.trained("tiny", "rounded")
        self.assertGreater(log["weights"]["lost_in_rounding"], 0)
        self.assertNotEqual(log["goal_before_rounding"], log["goal_after_rounding"])
        self.assertAlmostEqual(log["goal_before_rounding"], log["goal_after_rounding"], delta=0.01)
        self.assertAlmostEqual(log["held_out"][0]["goal"], 0.693147, delta=1e-5)  # the original: log 2, and KL 0
        self.assertEqual(log["untrained"], log["held_out"][0])
        self.assertIn("an_alternative_wins", log["untrained"])
        self.assertEqual([s["step"] for s in log["steps"]], [1, 2, 3])

    def test_training_improves_the_goal(self):
        # Every question has the same answer, so what is learned also helps the held-out ones.
        answer = torch.randint(0, 256, (60,), generator=torch.Generator().manual_seed(4)).tolist()
        lines = [{"id": str(q), "sample": k == "right", "kind": k, "prompt": f"Question {q}?", "answer": answer, "reject": 7 if k == "loop" else None}
                 for q in range(30) for k in ("loop", "right")]
        (self.dir / "same.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        for name in ("loop", "right", "remove", "add"):
            code, _, log = self.run_training(name, "better", limit=None, examples="same.jsonl")
            self.assertEqual(code, 0)
            log = json.loads(log.read_text(encoding="utf-8"))
            self.assertLess(log["goal_before_rounding"], log["untrained"]["goal"], name)

    def test_the_rule_for_stopping(self):
        measure, every = train.Training.measure, train.MEASURE_EVERY
        train.MEASURE_EVERY = 1
        try:
            for name, shares, steps in (("reached", [0.1, 0.34, 0.35], 2), ("above from the start", [0.35, 0.9, 0.9, 0.9], 3)):
                left = list(shares)
                # `any` must not decide.
                train.Training.measure = lambda self: {"goal": 0.5, "an_alternative_wins": 1.0, "alternatives_that_win": left.pop(0) if left else 0.9}
                _, _, log = self.run_training("loop", name, limit=None)
                log = json.loads(log.read_text(encoding="utf-8"))
                self.assertEqual(len(log["steps"]), steps)
                self.assertEqual((log["stopped"] is None, log["stop_rule"].startswith("not used: the untrained")), (steps == 3, steps == 3))
        finally:
            train.Training.measure, train.MEASURE_EVERY = measure, every

    def test_directions_start_where_the_goal_falls_fastest(self):
        ids = list(range(80))
        for op in ("add", "remove"):
            model, changes = self.loaded("columns", "direction", self.dir / f"places/{op}.json")
            run = lambda: model.lm_head(train.last_state(model, ids)).logsumexp(0).backward()

            def slope(v):
                """How fast the goal changes when both strengths leave zero together."""
                with torch.no_grad():
                    changes.trained["direction 0"].copy_(v)
                for x in changes.trained.values():
                    x.grad = None
                run()
                return abs(float(changes.trained["strength 0.0"].grad + changes.trained["strength 0.1"].grad))

            changes.start_directions(run)
            start = changes.trained["direction 0"].detach().clone()
            self.assertAlmostEqual(float(start.norm()), 1, places=5)
            best, random = slope(start), torch.Generator().manual_seed(5)
            others = [torch.randn(32, generator=random) for _ in range(30)] + [start + 0.02 * torch.randn(32, generator=random) for _ in range(30)]
            self.assertGreaterEqual(best * 1.0001, max(slope(v) for v in others), op)

    def test_too_long_examples_are_left_out_and_the_longest_is_tried_first(self):
        limit, goal, seen = train.MAX_TOKENS, train.loop_goal, []

        def watched(model, changes, example, original):
            seen.append((len(example["tokens"]), torch.is_grad_enabled()))
            return goal(model, changes, example, original)

        train.MAX_TOKENS, train.loop_goal = 100, watched
        try:
            _, log = self.trained("loop", "long")
        finally:
            train.MAX_TOKENS, train.loop_goal = limit, goal
        lengths = [len(f"Question {q}?") + 70 + 3 * q for q in range(12)]
        self.assertEqual(log["examples"]["too_long"], 2 * sum(n > 100 for n in lengths))
        self.assertGreater(log["examples"]["too_long"], 0)
        self.assertEqual(seen[0], (max(n for n in lengths if n <= 100), True))
        self.assertLessEqual(max(n for n, _ in seen), 100)

    def test_the_end_of_thinking_is_counted(self):
        look, asked = train.look_at_original, []

        def every_second(*args):
            result = look(*args)
            asked.append(len(asked) % 2)
            result["alternatives"] = [t for t in result["alternatives"] if t != 258] + [258] * asked[-1]
            return result

        train.look_at_original = every_second
        try:
            _, log = self.trained("loop", "think")
        finally:
            train.look_at_original = look
        self.assertEqual(len(asked), log["examples"]["training"] + log["examples"]["held_out"])
        self.assertEqual(log["examples_with_think_end_among_alternatives"], sum(asked))

    def test_the_goal_is_the_one_in_the_plan(self):
        model, changes = self.loaded()
        with torch.no_grad():
            changes.trained[DOWN].fill_(0.05)
        example = {"tokens": list(range(70)), "reject": 5}
        original = train.look_at_original(model, changes, train.AutoTokenizer.from_pretrained(self.base), example)
        plain = train.load_model(self.base, "cpu")
        z0 = plain.lm_head(train.last_state(plain, example["tokens"])).double()
        # The 20 likeliest after the penalty, without the loop's token and broken characters.
        penalized = [float(x) - (1.5 if t < 70 else 0) for t, x in enumerate(z0)]
        likeliest = sorted(range(259), key=lambda t: -penalized[t])[:20]
        tokenizer = train.AutoTokenizer.from_pretrained(self.base)
        c = [t for t in likeliest if t != 5 and "\ufffd" not in tokenizer.decode([t])]
        self.assertEqual(original["alternatives"], c)
        self.assertLess(len(c), 19)  # some were broken
        z = model.lm_head(train.last_state(model, example["tokens"])).double()
        preference = sum(-F.logsigmoid((z[k] - z[5]) - (z0[k] - z0[5])) for k in c) / len(c)
        others = [t for t in range(259) if t != 5 and t not in c]
        p0, p = z0[others].softmax(0), z[others].softmax(0)
        goal, more = train.loop_goal(model, changes, example, original)
        self.assertAlmostEqual(float(goal), float(preference + (p0 * (p0 / p).log()).sum()), delta=1e-5)
        self.assertGreater(more["kl"], 0)

    def test_answers_are_scored_in_pieces(self):
        model, _ = self.loaded()
        example = {"tokens": list(range(200)), "answer": list(range(50, 200))}
        logits = model(input_ids=torch.tensor([example["tokens"]]), use_cache=False).logits[0]
        wanted = F.cross_entropy(logits[49:199], torch.arange(50, 200))
        piece, train.PIECE = train.PIECE, 64
        try:
            goal, _ = train.answer_goal(model, example)
        finally:
            train.PIECE = piece
        self.assertAlmostEqual(float(goal), float(wanted), delta=1e-5)

    def test_questions_are_held_out_whole(self):
        examples = {f"{q}/{s}": {"id": str(q)} for q in range(25) for s in range(4) for q in [q]}
        training, held, questions = train.split(examples)
        self.assertEqual((questions, len(held), len(training)), (3, 12, 88))
        self.assertFalse({k.split("/")[0] for k in training} & {k.split("/")[0] for k in held})

    def test_wrong_input_is_refused(self):
        bad = self.dir / "places/bad.safetensors"
        for name, idx in ((DOWN, [5, 5]), (DOWN, [32 * 48]), ("mtp.fc.weight", [0])):
            save_file({f"{name}/idx": torch.tensor(idx, dtype=torch.uint64)}, bad)
            with self.assertRaises(ValueError):
                self.loaded("bad")
        with self.assertRaises(ValueError):  # columns that aren't listed
            self.loaded("some", "direction", self.dir / "places/add.json")


if __name__ == "__main__":
    unittest.main()
