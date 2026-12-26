"""Trains only the listed weights of Qwen3.5-0.8B and writes the new values as a patch.

Usage:
    python train.py --base <model folder> --examples examples.jsonl --list trainings.json
        --name <training> --out <folder> --device cuda:0|cpu --deadline <unix seconds> [--limit-steps N] [--shared <folder>]

Paths inside the list are relative to the list's folder. It writes
    <out>/<name>.safetensors   the patch, as crates/zerograd/src/patch.rs reads it
    <out>/<name>.json          the log
    <out>/<name>.state.pt      while unfinished; if it exists, training goes on from there
In the shared folder, trainings that run in the same job leave each other what the
original model said, which is the same for all of them.
Exit code 0 = done, 3 = stopped at the deadline with its state saved.

The model's own weights are frozen. Only the changes to the listed weights are
trained, so nothing else can move. Everything is computed in F32; the new values
are rounded to BF16 at the end.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

# Otherwise transformers downloads fast code from the internet by itself, and a
# later training could get another version. Must be set before the import.
os.environ["USE_HUB_KERNELS"] = "NO"

import safetensors
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

LIKELIEST = 20  # the alternatives are among this many tokens
PRESENCE_PENALTY = 1.5  # as in generate.rs
ENOUGH = 0.35  # stop when this share of the held-out alternatives beats the loop's token
MAX_TOKENS = 8_000  # longer examples are left out: 10,000 tokens don't fit into a T4 (docs/results/m7-training-trial.md)
BATCH = {"loop-start": 8, "right-answers": 1}
PASSES = {"loop-start": 1, "right-answers": 3}
END = ("<|im_end|>", "<|endoftext|>")  # the model stops at either
KIND = {"loop-start": "loop", "right-answers": "right"}
MEASURE_EVERY = 10  # steps between two looks at the held-out examples (loop-start)
SAVE_EVERY = 600  # seconds
SHARE_EVERY = 20  # loops between two looks at what other trainings have found out
PIECE = 1024  # tokens whose scores are in memory at once


class OutOfTime(Exception):
    pass


class Clock:
    """Asked before every example. Saves now and then, and stops in time."""

    def __init__(self, deadline, save):
        self.deadline, self.save = deadline, save
        self.last = self.saved = time.time()
        self.longest = 0.0

    def check(self):
        now = time.time()
        self.longest = max(self.longest, now - self.last)
        if now + 1.5 * self.longest + 5 > self.deadline:
            raise OutOfTime
        if now - self.saved > SAVE_EVERY:
            self.save()
            self.saved = time.time()
        self.last = time.time()


# ---- The weights that may change ----


class Placed(nn.Module):
    """Puts the trained values into one matrix each time the model reads it."""

    def __init__(self, changes, name):
        super().__init__()
        self.changes, self.name = changes, name

    def forward(self, weight):
        if self.changes.mode == "original":
            return weight
        values = self.changes.values(self.name)
        if self.changes.mode == "rounded":
            values = values.detach().to(torch.bfloat16).to(torch.float32)
        return weight.flatten().index_copy(0, self.changes.idx[self.name], values).view_as(weight)


class Changes:
    """The allowed weights: where they are, their old values, and what is trained."""

    def __init__(self, model, base, places, form="free", groups=None):
        device = model.device
        self.mode = "training"  # or "original", "rounded"
        self.probe = None  # see start_directions
        self.idx = {name.removesuffix("/idx"): idx for name, idx in load_file(places).items()}
        if form == "direction":
            self.idx = self.read_groups(groups, base, device)
        self.old = {}
        parameters = dict(model.named_parameters())
        for name, idx in self.idx.items():
            weight = parameters.get(model_name(name))
            if weight is None:
                raise ValueError(f"{name} isn't part of the text model")
            if idx.dtype != torch.uint64 or idx.ndim != 1 or not len(idx):
                raise ValueError(f"{name}: the places must be a list of U64")
            idx = idx.to(torch.int64)
            if idx[0] < 0 or idx[-1] >= weight.numel() or not bool((idx[1:] > idx[:-1]).all()):
                raise ValueError(f"{name}: the places must be ascending and inside the tensor")
            old = base_tensor(base, name).flatten()[idx]
            if old.dtype != torch.bfloat16:
                raise ValueError(f"{name} isn't BF16 in the base model")
            self.idx[name], self.old[name] = idx.to(device), old.to(device, torch.float32)
            if not torch.equal(weight.flatten()[self.idx[name]], self.old[name]):
                raise ValueError(f"{name}: the loaded model doesn't match its file")
        if form == "free":
            self.trained = {name: torch.zeros_like(old, requires_grad=True) for name, old in self.old.items()}
        self.form = form
        # The word table is used twice (reading and scoring), so look for every use.
        targets = {id(parameters[model_name(name)]): name for name in self.idx}
        uses = [(m, part, targets[id(p)]) for m in model.modules() for part, p in m._parameters.items() if id(p) in targets]
        for module, part, name in uses:
            parametrize.register_parametrization(module, part, Placed(self, name))

    def read_groups(self, path, base, device):
        """One trained direction per group and one strength per target. Gives the columns' places."""
        self.trained, self.uses, self.columns = {}, {}, {}
        groups = json.loads(Path(path).read_text(encoding="utf-8"))
        for group in groups:
            if group["op"] not in ("remove", "add"):
                raise ValueError(f"unknown op {group['op']!r}")
            for target in group["targets"]:
                self.columns.setdefault(target["tensor"], set()).update(target["columns"])
        idx = {}
        for name, columns in self.columns.items():
            self.columns[name] = columns = sorted(columns)
            rows, width = base_tensor(base, name).shape
            if not columns or columns[0] < 0 or columns[-1] >= width:
                raise ValueError(f"{name}: a column is outside the matrix")
            places = (torch.arange(rows)[:, None] * width + torch.tensor(columns)).flatten()
            if name not in self.idx or not torch.isin(places, self.idx[name].to(torch.int64)).all():
                raise ValueError(f"{name}: a column isn't among the places")
            idx[name] = places.to(torch.uint64)
        for g, group in enumerate(groups):
            rows = {len(idx[t["tensor"]]) // len(self.columns[t["tensor"]]) for t in group["targets"]}
            if len(rows) != 1:
                raise ValueError("the targets of a group need columns of the same length")
            # Only a placeholder; start_directions finds the real start.
            self.trained[f"direction {g}"] = torch.ones(rows.pop(), device=device, requires_grad=True)
            for t, target in enumerate(group["targets"]):
                strength = f"strength {g}.{t}"
                self.trained[strength] = torch.zeros((), device=device, requires_grad=True)
                where = torch.tensor([self.columns[target["tensor"]].index(c) for c in target["columns"]], device=device)
                self.uses.setdefault(target["tensor"], []).append((group["op"], f"direction {g}", strength, where))
        return idx

    def start_directions(self, goal):
        """Starts each direction where the goal falls fastest when its strength leaves zero.
        A random start would hardly turn at the low learning rates. `goal` runs the goal
        and its backward pass once, with free changes of zero to all columns."""
        self.probe = {name: torch.zeros_like(old, requires_grad=True) for name, old in self.old.items()}
        try:
            goal()
            found = {}
            for name, targets in self.uses.items():
                shape = (-1, len(self.columns[name]))
                G, W = self.probe[name].grad.view(shape).cpu().double(), self.old[name].view(shape).cpu().double()
                for op, direction, _, where in targets:
                    g, w = G[:, where.cpu()], W[:, where.cpu()]
                    found.setdefault(direction, [op, 0])[1] += g.sum(1) if op == "add" else (w @ g.T + g @ w.T) / 2
        finally:
            self.probe = None
        for direction, (op, x) in found.items():
            if op == "remove":
                # The slope is -v'(WG')v, so the best v is an eigenvector.
                strengths, vectors = torch.linalg.eigh(x)
                x = vectors[:, strengths.abs().argmax()]
            if not x.isfinite().all() or not x.any():
                raise ValueError(f"{direction}: the first examples have no usable gradient")
            with torch.no_grad():
                self.trained[direction].copy_(x / x.norm())

    def values(self, name):
        """The allowed weights of one matrix as they are now, in F32."""
        if self.probe:
            return self.old[name] + self.probe[name]
        if self.form == "free":
            return self.old[name] + self.trained[name]
        matrix = self.old[name].view(-1, len(self.columns[name]))
        for op, direction, strength, where in self.uses[name]:
            v, s = self.trained[direction], self.strength(strength)
            v = v / v.norm()
            w = matrix[:, where]
            w = w - s * torch.outer(v, v @ w) if op == "remove" else w + s * v[:, None]
            matrix = matrix.index_copy(1, where, w)
        return matrix.flatten()

    def strength(self, name):
        """Adam moves every trained number by about the learning rate per step, whatever its size.
        A free column has one number per row, so it moves sqrt(rows) times as far. Without this
        factor, a strength could reach only about 0.03 in a whole training, but `remove` may need 1."""
        rows = len(self.trained[name.split(".")[0].replace("strength", "direction")])
        return math.sqrt(rows) * self.trained[name]

    @torch.no_grad()
    def patch(self):
        """The patch, and how many weights may change, did change, and were lost in rounding."""
        tensors, count = {}, {"allowed": 0, "changed": 0, "lost_in_rounding": 0}
        for name, old in self.old.items():
            values = self.values(name)
            new, before = values.to(torch.bfloat16), old.to(torch.bfloat16)
            kept = new != before
            count["allowed"] += len(old)
            count["changed"] += int(kept.sum())
            count["lost_in_rounding"] += int(((values != old) & ~kept).sum())
            if kept.any():
                tensors[f"{name}/idx"] = self.idx[name][kept].to(torch.uint64).cpu()
                tensors[f"{name}/old"], tensors[f"{name}/new"] = before[kept].cpu(), new[kept].cpu()
        return tensors, count


def model_name(name):
    """transformers' text model leaves out one part of the names in the file."""
    return name.replace("model.language_model.", "model.", 1)


def base_tensor(base, name):
    for path in sorted(Path(base).glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            if name in f.keys():
                return f.get_tensor(name)
    raise ValueError(f"the base model has no tensor {name}")


def load_model(base, device):
    model, info = Qwen3_5ForCausalLM.from_pretrained(base, dtype=torch.float32, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"the model didn't load completely: {info}")
    model.to(device).requires_grad_(False)
    # Computes each layer again on the way back instead of keeping everything.
    # transformers does this only in training mode; the model has no dropout.
    model.activation_checkpointing_enable()
    model.disable_input_require_grads()  # no gradients below the first changed layer
    return model.train()


# ---- The two goals ----


def last_state(model, tokens):
    """What the model knows after the last token: 1,024 numbers that `lm_head` turns into scores."""
    ids = torch.tensor([tokens], device=model.device)
    return model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]


@torch.no_grad()
def look_at_original(model, changes, tokenizer, example):
    """The original's state at the loop start, and its other likely tokens there."""
    mode, changes.mode = changes.mode, "original"
    try:
        state = last_state(model, example["tokens"])
        z = model.lm_head(state)
    finally:
        changes.mode = mode
    # llama.cpp counts the question's tokens too, and the window covers the whole text.
    z[torch.tensor(example["tokens"], device=z.device).unique()] -= PRESENCE_PENALTY
    likely = [t for t in z.topk(min(LIKELIEST, len(z))).indices.tolist() if t != example["reject"]]
    whole = [t for t in likely if (text := tokenizer.decode([t])) and "\ufffd" not in text]
    return {"state": state.cpu().clone(), "alternatives": whole}  # a copy: on the CPU, a piece would keep the whole text's states


def loop_goal(model, changes, example, original):
    """Prefer the alternatives to the token that began the loop, and keep all other scores."""
    with torch.no_grad():
        mode, changes.mode = changes.mode, "original"
        z0 = model.lm_head(original["state"].to(model.device))
        changes.mode = mode
    z = model.lm_head(last_state(model, example["tokens"]))
    r, c = example["reject"], torch.tensor(original["alternatives"], dtype=torch.int64, device=z.device)
    preference = -F.logsigmoid((z[c] - z[r]) - (z0[c] - z0[r])).mean()
    others = torch.ones_like(z, dtype=torch.bool)
    others[c] = others[r] = False
    p0, p = z0[others].log_softmax(0), z[others].log_softmax(0)
    kl = (p0.exp() * (p0 - p)).sum()
    wins = z[c] > z[r]
    more = {"preference": float(preference.detach()), "kl": float(kl.detach()), "an_alternative_wins": float(wins.any()),
            # Liquid AI's measure (`chosen_win`), which decides when to stop.
            "alternatives_that_win": float(wins.float().mean())}
    return preference + kl, more


def answer_goal(model, example):
    """Ordinary next-token training on the answer; the question is only read."""
    tokens, start = example["tokens"], len(example["tokens"]) - len(example["answer"])
    ids = torch.tensor([tokens], device=model.device)
    states = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0, start - 1:]

    def piece(states, wanted):
        return F.cross_entropy(model.lm_head(states), wanted, reduction="sum")

    wanted = ids[0, start:]
    # All scores at once would take 1 MB per token.
    total = sum(checkpoint(piece, s, w, use_reentrant=False) for s, w in zip(states.split(PIECE), wanted.split(PIECE)))
    return total / len(wanted), {}


# ---- Examples ----


def read_examples(path, way, tokenizer):
    """The examples for one way of training, and how many were too long."""
    examples, too_long, vocabulary = {}, 0, len(tokenizer)
    ends = [tokenizer.convert_tokens_to_ids(t) for t in END]
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        e = json.loads(line)
        if e["kind"] not in KIND.values():
            raise ValueError(f"line {number}: unknown kind {e['kind']!r}")
        if e["kind"] != KIND[way]:
            continue
        ids = e["answer"] + ([e["reject"]] if way == "loop-start" else [])
        if not e["answer"] or not all(isinstance(t, int) and 0 <= t < vocabulary for t in ids):
            raise ValueError(f"line {number}: an unknown token, or no answer")
        # llama-server's tokens include the end token. Without it, the model wouldn't learn to stop.
        if way == "right-answers" and e["answer"][-1] not in ends:
            e["answer"].append(ends[0])
        key = f"{e['id']}/{e['sample']}"
        if key in examples:
            raise ValueError(f"line {number}: {key} is there twice")
        e["tokens"] = tokenizer(e["prompt"], add_special_tokens=False)["input_ids"] + e["answer"]
        if len(e["tokens"]) > MAX_TOKENS:
            too_long += 1
            continue
        examples[key] = e
    return examples, too_long


def split(examples):
    """Holds out a tenth of the questions with all their answers; the same ones for every setting and seed."""
    questions = sorted({e["id"] for e in examples.values()}, key=lambda q: hashlib.sha256(str(q).encode()).digest())
    if len(questions) < 2:
        raise ValueError("training needs examples from at least two questions")
    held = set(questions[: math.ceil(len(questions) / 10)])
    return [k for k, e in examples.items() if e["id"] not in held], [k for k, e in examples.items() if e["id"] in held], len(held)


# ---- Training ----


def sha256(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, save):
    """An interrupted write must not destroy the old file."""
    part = path.with_name(path.name + ".part")
    save(part)
    os.replace(part, path)


def fla_version():
    """transformers uses this fast code by itself if it can be loaded, which can change results."""
    try:
        import fla
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
        return getattr(fla, "__version__", "unknown")
    except Exception:
        return None


def number(x):
    return x if math.isfinite(x) else None  # JSON has no NaN


class Training:
    def __init__(self, args, setting, settings):
        folder = Path(args.list).parent
        self.way, self.batch = setting["way"], BATCH[setting["way"]]
        self.model = load_model(args.base, args.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.base)
        groups = folder / setting["groups"] if setting["form"] == "direction" else None
        self.changes = Changes(self.model, args.base, folder / setting["places"], setting["form"], groups)
        self.optimizer = torch.optim.Adam(self.changes.trained.values(), lr=setting["learning_rate"])
        self.examples, self.too_long = read_examples(args.examples, self.way, self.tokenizer)
        training, self.held, self.held_questions = split(self.examples)
        shuffled, self.order = random.Random(setting["seed"]), []
        for _ in range(PASSES[self.way]):
            shuffled.shuffle(training)
            self.order += training
        self.per_pass = len(training)
        if args.limit_steps is not None:
            self.order = self.order[: args.limit_steps * self.batch]

        # Everything that must survive a stop.
        self.state = {"settings": settings, "step": 0, "steps": [], "held_out": [], "originals": {}, "stopped": None, "directions_ready": False, "seconds": 0.0, "sessions": 0}
        self.path = Path(args.out) / f"{setting['name']}.state.pt"
        if self.path.exists():
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            if saved["run"]["settings"] != settings:
                raise SystemExit(f"{self.path} belongs to a training with other settings or files")
            self.state = saved["run"]
            with torch.no_grad():
                for name, x in self.changes.trained.items():
                    x.copy_(saved["trained"][name])
            self.optimizer.load_state_dict(saved["optimizer"])
        self.state["sessions"] += 1
        self.before, self.started = self.state["seconds"], time.time()
        self.clock = Clock(args.deadline, self.save)
        self.name, self.shared, self.seen = setting["name"], args.shared, {}

    def save(self):
        self.state["seconds"] = self.before + time.time() - self.started
        trained = {name: x.detach() for name, x in self.changes.trained.items()}
        write(self.path, lambda p: torch.save({"run": self.state, "trained": trained, "optimizer": self.optimizer.state_dict()}, p))

    def goal(self, key):
        if self.way == "loop-start":
            return loop_goal(self.model, self.changes, self.examples[key], self.state["originals"][key])
        return answer_goal(self.model, self.examples[key])

    def try_longest(self):
        """If the memory is too small, that should show in the first minute, not after an hour."""
        self.clock.check()
        key = max(self.examples, key=lambda k: len(self.examples[k]["tokens"]))
        if self.way == "loop-start" and key not in self.state["originals"]:
            self.state["originals"][key] = look_at_original(self.model, self.changes, self.tokenizer, self.examples[key])
        self.goal(key)[0].backward()
        self.optimizer.zero_grad()

    def first_batch(self):
        for key in self.order[: self.batch]:
            self.clock.check()
            self.goal(key)[0].backward()

    def share(self):
        """Takes over what other trainings of this job asked the original, and leaves them ours.
        Each writes only its own file, so they can't disturb each other."""
        if not self.shared:
            return
        self.shared.mkdir(parents=True, exist_ok=True)
        originals, about = self.state["originals"], {k: self.state["settings"][k] for k in ("examples_file", "train_py")}
        own = self.shared / f"{self.name}.pt"
        for path in sorted(self.shared.glob("*.pt")):
            written = path.stat().st_mtime_ns
            if path != own and self.seen.get(path) != written:
                self.seen[path] = written
                theirs = torch.load(path, map_location="cpu", weights_only=True)
                if theirs["about"] == about:
                    originals.update({k: v for k, v in theirs["originals"].items() if k in self.examples and k not in originals})
        write(own, lambda p: torch.save({"about": about, "originals": originals}, p))

    def prepare(self):
        """Asks the original once about every loop, before anything is trained."""
        if self.way != "loop-start":
            return 0
        originals = self.state["originals"]
        keys = list(dict.fromkeys(self.held + self.order))
        random.Random(self.name).shuffle(keys)  # two trainings side by side start with different loops
        for n, key in enumerate(keys):
            if n % SHARE_EVERY == 0:
                self.share()
            if key not in originals:
                self.clock.check()
                originals[key] = look_at_original(self.model, self.changes, self.tokenizer, self.examples[key])
        self.share()
        usable = lambda keys: [k for k in keys if originals[k]["alternatives"]]
        dropped = len(set(self.held + self.order)) - len(set(usable(self.held + self.order)))
        self.held, self.order = usable(self.held), usable(self.order)
        if not self.held or not self.order:
            raise SystemExit("no usable examples are left")
        return dropped

    @torch.no_grad()
    def measure(self):
        """The averages over the held-out examples."""
        sums = {}
        for key in self.held:
            self.clock.check()
            goal, more = self.goal(key)
            for name, x in {"goal": float(goal), **more}.items():
                sums[name] = sums.get(name, 0.0) + x
        return {name: number(x / len(self.held)) for name, x in sums.items()}

    def stop_rule(self):
        if self.way != "loop-start":
            return "not used: only for loop-start"
        if (self.state["held_out"][0]["alternatives_that_win"] or 0) >= ENOUGH:
            return f"not used: the untrained model is already at {ENOUGH:.0%} or above"
        return "used"

    def one_step(self):
        state, started = self.state, time.time()
        keys = self.order[state["step"] * self.batch:][: self.batch]
        self.optimizer.zero_grad()
        line = {"step": state["step"] + 1, "goal": 0.0}
        for key in keys:
            self.clock.check()
            goal, more = self.goal(key)
            (goal / len(keys)).backward()
            for name, x in {"goal": float(goal.detach()), **more}.items():
                line[name] = line.get(name, 0.0) + x / len(keys)
        gradients = [x.grad for x in self.changes.trained.values()]
        if not math.isfinite(line["goal"]) or not all(bool(g.isfinite().all()) for g in gradients):
            state["stopped"] = "the goal or its gradients are no longer finite numbers"
            return
        self.optimizer.step()
        line["tokens"] = sum(len(self.examples[k]["tokens"]) for k in keys)
        line["seconds"] = round(time.time() - started, 2)
        state["steps"].append(line)
        state["step"] += 1
        print(json.dumps(line), flush=True)

    def run(self):
        state = self.state
        self.try_longest()
        dropped = self.prepare()
        if self.changes.form == "direction" and not state["directions_ready"]:
            self.changes.start_directions(self.first_batch)
            state["directions_ready"] = True
        steps = math.ceil(len(self.order) / self.batch)
        every = MEASURE_EVERY if self.way == "loop-start" else self.per_pass
        while True:
            done = state["step"] >= steps or state["stopped"]
            measured = state["held_out"] and state["held_out"][-1]["step"] == state["step"]
            if not measured and (done or state["step"] % every == 0):
                now = {"step": state["step"], **self.measure()}
                state["held_out"].append(now)
                print("held out:", json.dumps(now), flush=True)
                rule = self.stop_rule()
                if state["step"] == 0:
                    print("rule for stopping early:", rule, flush=True)
                if not done and rule == "used" and state["step"] and (now["alternatives_that_win"] or 0) >= ENOUGH:
                    state["stopped"] = f"at least {ENOUGH:.0%} of the held-out alternatives win"
            if done or state["stopped"]:
                break
            self.one_step()
        self.changes.mode = "rounded"
        rounded = self.measure()
        self.changes.mode = "training"
        patch, count = self.changes.patch()
        kept = set(self.held + self.order)
        think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        return patch, {
            "steps_planned": steps,
            "stopped": state["stopped"],
            "examples": {"training": len(set(self.order)), "held_out": len(self.held), "held_out_questions": self.held_questions, "without_alternatives": dropped, "too_long": self.too_long},
            "held_out_share": len(self.held) / (len(self.held) + len(set(self.order))),
            "untrained": state["held_out"][0],
            "stop_rule": self.stop_rule(),
            # Ending the thinking is one way out of a loop, and may cost right answers.
            "examples_with_think_end_among_alternatives": sum(think_end in state["originals"][k]["alternatives"] for k in kept) if self.way == "loop-start" else None,
            "goal_before_rounding": state["held_out"][-1]["goal"],
            "goal_after_rounding": rounded["goal"],
            "rounded": rounded,
            "weights": count,
            "strengths": {n: float(self.changes.strength(n).detach()) for n in self.changes.trained if n.startswith("strength")},
            "held_out": state["held_out"],
            "steps": state["steps"],
        }


def versions(device):
    gpu = torch.device(device).type == "cuda"
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "safetensors": safetensors.__version__, "fla": fla_version(), "cuda": torch.version.cuda if gpu else None,
            "gpu": torch.cuda.get_device_name(device) if gpu else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--base", "--examples", "--list", "--name", "--out", "--device"):
        ap.add_argument(name, required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--limit-steps", type=int)
    ap.add_argument("--shared", type=Path)
    args = ap.parse_args(argv)
    transformers.utils.logging.disable_progress_bar()  # it fills Kaggle's log

    found = [t for t in json.loads(Path(args.list).read_text(encoding="utf-8")) if t["name"] == args.name]
    if len(found) != 1:
        sys.exit(f"{len(found)} trainings are called {args.name}")
    setting, folder, out = found[0], Path(args.list).parent, Path(args.out)
    if setting["way"] not in KIND or setting["form"] not in ("free", "direction"):
        sys.exit(f"unknown way or form in {setting}")
    settings = {**setting, "limit_steps": args.limit_steps, "examples_file": sha256(args.examples), "places_file": sha256(folder / setting["places"]),
                "groups_file": sha256(folder / setting["groups"]) if setting.get("groups") else None, "train_py": sha256(__file__)}
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{args.name}.json"
    if log.exists():
        sys.exit(f"{log} exists already; finished trainings are never overwritten")

    training = Training(args, setting, settings)
    try:
        patch, result = training.run()
    except OutOfTime:
        training.save()
        print(f"out of time at step {training.state['step']}; the state is saved", flush=True)
        return 3
    gpu = training.model.device.type == "cuda"
    result = {"settings": settings, "versions": versions(args.device), **result,
              "seconds": round(training.before + time.time() - training.started, 1), "sessions": training.state["sessions"],
              # Of the last session.
              "peak_memory_mib": round(torch.cuda.max_memory_allocated(args.device) / 2**20) if gpu else None}
    write(out / f"{args.name}.safetensors", lambda p: save_file(patch, p))
    write(log, lambda p: p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))
    training.path.unlink(missing_ok=True)
    print(json.dumps({k: result[k] for k in ("stopped", "untrained", "goal_before_rounding", "goal_after_rounding", "weights", "seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
