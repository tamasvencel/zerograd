"""How far a changed model has moved from the original: in its predictions and in its weights.

    tools/.venv/Scripts/python tools/train/side_effects.py text
    tools/.venv-ref/Scripts/python tools/train/side_effects.py predictions --base models/base --out <new.json> hand=<model> trained=<model> ...
    tools/.venv-ref/Scripts/python tools/train/side_effects.py weights --base models/base --out <new.json> hand=<model> trained=<model> ...

A <model> is a patch file against the base, or a whole model folder. An edit made
in several steps needs its built folder, because its last patch only fits the
step before.

`text` gets the passages' source once, into third_party/wikitext (needs pyarrow).

`predictions`: KL(original || model) in nats, 0 = the same, averaged over what
the model expects after every token of 200 passages of 512 tokens. They are cut
from WikiText-103's test part and drawn with seed 1. All in F32, one model in
memory at a time.
    The original's log-probabilities would take 100 GB. Its last hidden states
take 0.42 GB (in --work) and give exactly the same numbers once they are
multiplied with its word table again, so those are kept.

`weights`: size of the change per layer, and its cosine to the first model's.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# No fast code from the internet, as in train.py. Must be set before transformers is imported.
os.environ["USE_HUB_KERNELS"] = "NO"

ROOT = Path(__file__).resolve().parents[2]
WIKITEXT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TEXT = ROOT / "third_party/wikitext/test.txt"  # all lines of that file, one after the other
TEXT_SHA256 = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"
PASSAGES, LENGTH, SEED = 200, 512, 1
PIECE = 32  # positions whose scores for all 248,320 tokens are in memory together
WORD_TABLE = "model.language_model.embed_tokens.weight"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_text() -> None:
    import pyarrow.parquet as pq

    with urllib.request.urlopen(WIKITEXT, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != WIKITEXT_SHA256:
        sys.exit("WikiText's test file has another fingerprint than expected")
    text = "".join(pq.read_table(io.BytesIO(data))["text"].to_pylist()).encode()
    if hashlib.sha256(text).hexdigest() != TEXT_SHA256:
        sys.exit("the text in WikiText's test file has another fingerprint than expected")
    TEXT.parent.mkdir(parents=True, exist_ok=True)
    TEXT.write_bytes(text)
    print("ok:", TEXT)


def draw(ids: list[int], count: int = PASSAGES, length: int = LENGTH, seed: int = SEED) -> list[list[int]]:
    """Cuts the text into pieces that don't overlap, and draws some of them."""
    pieces = [ids[i : i + length] for i in range(0, len(ids) - length + 1, length)]
    return random.Random(seed).sample(pieces, count)


# Weights

def base_tensors(base: Path) -> dict:
    """Tensor name -> the open file it is in."""
    from safetensors import safe_open

    files = [safe_open(f, "pt") for f in sorted(base.glob("*.safetensors"))]
    if not files:
        sys.exit(f"no safetensors files in {base}")
    return {name: f for f in files for name in f.keys()}


def changes(base: Path, model: Path):
    """For every changed tensor: name, flat positions, old and new values (in the file's type)."""
    import torch

    original = base_tensors(base)
    if model.is_dir():
        other = base_tensors(model)
        if other.keys() != original.keys():
            sys.exit(f"{model} doesn't have the same tensors as the base")
        for name in sorted(original):
            old, new = original[name].get_tensor(name), other[name].get_tensor(name)
            if old.shape != new.shape or old.dtype != new.dtype:
                sys.exit(f"{model}: {name} has another shape or type than in the base")
            old, new = old.flatten(), new.flatten()
            idx = (old != new).nonzero().flatten()
            if len(idx):
                yield name, idx, old[idx], new[idx]
        return
    from safetensors.torch import load_file

    patch = load_file(model)
    names = sorted(k.removesuffix("/idx") for k in patch if k.endswith("/idx"))
    if len(patch) != 3 * len(names):
        sys.exit(f"{model} is not a patch")
    for name in names:
        idx, old, new = patch[f"{name}/idx"].long(), patch[f"{name}/old"], patch[f"{name}/new"]
        if name not in original:
            sys.exit(f"{model}: the base has no {name}")
        have = original[name].get_tensor(name).flatten()
        if len(idx) and int(idx.max()) >= len(have) or not torch.equal(have[idx], old):
            sys.exit(f"{model}: {name} has other old values than the base, so the patch doesn't belong to it")
        yield name, idx, old, new


def layer(name: str) -> str:
    """The text model's layers by number; the vision part and the unused `mtp` layer also have numbers."""
    m = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
    return f"layer {m[1]}" if m else name


def compare_weights(base: Path, models: dict[str, Path]) -> dict:
    """Per model and layer: changed weights, size of the change, and cosine to the first model's change."""
    first, out = None, {}
    for label, path in models.items():
        delta, rows = {}, {}
        for name, idx, old, new in changes(base, path):
            old, d = old.double(), new.double() - old.double()
            delta[name] = (idx, d)
            for key in (layer(name), "all"):
                r = rows.setdefault(key, {"changed": 0, "squares": 0.0, "old": 0.0, "largest": 0.0, "dot": 0.0})
                r["changed"] += len(idx)
                r["squares"] += float(d @ d)
                r["old"] += float(old @ old)
                r["largest"] = max(r["largest"], float(d.abs().max()) if len(d) else 0.0)
                r["dot"] += dot(first[name], (idx, d)) if first and name in first else 0.0
        out[label] = {}
        for key in sorted(rows, key=lambda k: (k == "all", [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", k)])):
            r = rows[key]
            size = r["squares"] ** 0.5
            # `relative` compares with the same weights before the change.
            line = {"changed": r["changed"], "size": size, "relative": size / r["old"] ** 0.5 if r["old"] else None, "largest": r["largest"]}
            if first is not None:
                theirs = next(iter(out.values())).get(key, {}).get("size", 0.0)
                line["cosine"] = r["dot"] / (size * theirs) if size and theirs else None  # None: only one of them changed this layer
            out[label][key] = line
        if first is None:
            first = delta
    return out


def dot(a, b) -> float:
    """Of two changes that needn't have the same positions."""
    import torch

    (i, x), (j, y) = a, b
    both = torch.isin(i, j), torch.isin(j, i)  # positions are ascending, so what is left lines up
    return float(x[both[0]] @ y[both[1]])


# Predictions

def load_model(base: Path, change: Path | None, device: str):
    """The base in F32, with a patch applied; or a whole other model."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    folder = change if change and change.is_dir() else base
    model = Qwen3_5ForConditionalGeneration.from_pretrained(folder, dtype=torch.float32).to(device).eval()
    if change and not change.is_dir():
        own = dict(model.named_parameters())
        for name, idx, _, new in changes(base, change):
            if name.startswith("mtp."):  # transformers leaves this part out; it doesn't predict anything here
                continue
            own[name].data.view(-1)[idx.to(device)] = new.float().to(device)
    return model


def hidden(model, ids):
    """What the last layer gives for one passage, before the word table."""
    import torch

    # A passage is no picture and no chat, so the positions are simply 0, 1, 2, ...
    return model.model(input_ids=ids[None].to(model.device), attention_mask=torch.ones_like(ids)[None].to(model.device), use_cache=False).last_hidden_state[0]


def kl(h_original, table_original, h_model, table_model):
    """KL(original || model) at every position, and whether the likeliest token is the same."""
    import torch

    out, same = [], []
    for i in range(0, len(h_original), PIECE):
        # Rounding errors of F32 would be as large as a very small KL.
        p = (h_original[i : i + PIECE] @ table_original.T).double().log_softmax(-1)
        q = (h_model[i : i + PIECE] @ table_model.T).double().log_softmax(-1)
        out.append((p.exp() * (p - q)).sum(-1).cpu())
        same.append((p.argmax(-1) == q.argmax(-1)).cpu())
    return torch.cat(out), torch.cat(same)


def reference(base: Path, ids, folder: Path, device: str) -> Path:
    """Saves the original's hidden states, or finds them from an earlier start."""
    import torch
    import transformers
    from safetensors import safe_open
    from safetensors.torch import save_file

    about = {
        "base": " ".join(sha256(f) for f in sorted(base.glob("*.safetensors"))),
        "passages": hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest(),
        "versions": f"torch {torch.__version__}, transformers {transformers.__version__}, {device.split(':')[0]}, fla {has_fla()}",
    }
    name = hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:16]
    path = folder / f"original-{name}.safetensors"
    if path.exists():
        with safe_open(path, "pt") as f:
            if f.metadata() == about:
                return path
    folder.mkdir(parents=True, exist_ok=True)
    model = load_model(base, None, device)
    states = torch.stack([hidden(model, x).cpu() for x in ids])
    part = path.with_suffix(".part")
    save_file({"hidden": states}, part, metadata=about)
    part.replace(path)
    return path


def has_fla() -> bool:
    """transformers uses this package by itself if it is there, and results can change a little."""
    return importlib.util.find_spec("fla") is not None


def move(base: Path, change: Path, ids, saved: Path, device: str) -> dict:
    """How far one model's predictions are from the original's."""
    import torch
    from safetensors import safe_open

    model = load_model(base, change, device)
    table = model.lm_head.weight
    # An edit rarely touches the word table (1 GB); then one copy is enough.
    original = base_tensors(base)[WORD_TABLE].get_tensor(WORD_TABLE)
    rows = range(0, len(table), 8192)
    if all(torch.equal(original[i : i + 8192].float().to(device), table[i : i + 8192]) for i in rows):
        original = table
    else:
        original = original.float().to(device)
    passages, same = [], 0
    with safe_open(saved, "pt") as f:
        states = f.get_slice("hidden")
        for n, x in enumerate(ids):
            each, equal = kl(states[n].to(device), original, hidden(model, x), table)
            passages.append(float(each.mean()))
            same += int(equal.sum())
    values = torch.tensor(passages, dtype=torch.float64)
    return {
        "kl": float(values.mean()),
        "standard_error": float(values.std() / len(values) ** 0.5) if len(values) > 1 else None,
        "same_likeliest_token": same / ids.numel(),
        "kl_per_passage": passages,
    }


def prepare(threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)


def alone(threads: int, function, *args):
    """Runs it in a process of its own. PyTorch keeps a deleted model's memory
    otherwise, and the next model would come on top."""
    with ProcessPoolExecutor(1, initializer=prepare, initargs=(threads,)) as pool:
        return pool.submit(function, *args).result()


def predictions(base: Path, models: dict[str, Path], out: Path, work: Path, device: str, limit: int, threads: int) -> None:
    import torch
    import transformers

    if not TEXT.exists() or sha256(TEXT) != TEXT_SHA256:
        sys.exit(f"{TEXT} is missing or changed; get it with `side_effects.py text`")
    tokenizer = transformers.AutoTokenizer.from_pretrained(base)
    tokens = tokenizer(TEXT.read_bytes().decode(), add_special_tokens=False)["input_ids"]
    ids = torch.tensor(draw(tokens)[:limit])
    start = time.time()
    saved = alone(threads, reference, base, ids, work, device)
    print(f"the original's numbers: {saved} ({saved.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s)", flush=True)
    result = {
        "text": f"WikiText-103 (raw), test part, sha256:{TEXT_SHA256}", "passages": len(ids), "length": LENGTH, "seed": SEED,
        "passages_sha256": hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "fla": has_fla()}, "device": device, "models": {},
    }
    for label, path in models.items():
        start = time.time()
        r = result["models"][label] = alone(threads, move, base, path, ids, saved, device)
        out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")  # after every model, in case a later one fails
        print(f"{label}: KL {r['kl']:.6f}, the same likeliest token at {r['same_likeliest_token']:.2%} of the places ({time.time() - start:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("text")
    for what in ("predictions", "weights"):
        p = sub.add_parser(what)
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("models", nargs="+", metavar="name=<patch or folder>")
        if what == "predictions":
            p.add_argument("--work", type=Path, default=ROOT / "target/tmp/side-effects")
            p.add_argument("--device", default="cpu")
            p.add_argument("--limit", type=int, default=PASSAGES, help="only the first N passages, for a trial")
    a = ap.parse_args()
    if a.what == "text":
        return get_text()

    import torch

    torch.set_num_threads(a.threads)
    models = {}
    for m in a.models:
        label, equals, path = m.partition("=")
        if not equals or label in models or not Path(path).exists():
            sys.exit(f"{m}: expected a new name, = and an existing patch or folder")
        models[label] = Path(path)
    if a.out.exists():
        sys.exit(f"{a.out} already exists; results are never overwritten")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.what == "predictions":
        return predictions(a.base, models, a.out, a.work, a.device, a.limit, a.threads)
    result = compare_weights(a.base, models)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for label, rows in result.items():
        for key, r in rows.items():
            cosine = f", cosine {r['cosine']:+.4f}" if r.get("cosine") is not None else ""
            print(f"{label}, {key}: {r['changed']} weights, size {r['size']:.5g}{cosine}")


if __name__ == "__main__":
    main()
