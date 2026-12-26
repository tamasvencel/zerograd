"""Brings another copy of the model into the exact form of our base, so that
`zerograd import` takes it: the same tensors, names and number formats.

    python tools/checkpoint/fit.py <their folder> <new folder> [--base models/base]

Programs save the same model in different ways. This handles: other number formats,
other name prefixes, several files, a separate copy of the word table, and left-out
tensors that a text test never uses. Everything it does is printed. Anything else is refused.
"""
import argparse, collections, json, shutil, sys
from pathlib import Path

import numpy as np

CHUNK = 1 << 24  # numbers at a time, so that memory stays low
KINDS = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
TEXT, VISION = "model.language_model.", "model.visual."
UNUSED = ("mtp.", VISION)  # may be missing: the tests never use them
WORDS, OUTPUT = TEXT + "embed_tokens.weight", "lm_head.weight"


class Tensor:
    def __init__(self, path: Path, start: int, info: dict):
        self.kind, self.shape = info["dtype"], info["shape"]
        if self.kind not in KINDS:
            sys.exit(f"{path.name}: the number format {self.kind} isn't supported")
        first, last = info["data_offsets"]
        count = (last - first) // KINDS[self.kind].itemsize
        self.data = np.memmap(path, KINDS[self.kind], "r", start + first, (count,))


def read(folder: Path) -> dict[str, Tensor]:
    found = {}
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        sys.exit(f"no .safetensors files in {folder}")
    for path in files:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for name, info in header.items():
            if name in found:
                sys.exit(f"{name} is in two files")
            found[name] = Tensor(path, 8 + size, info)
    return found


def our_name(name: str, base: dict) -> str:
    """The base's name for one of their tensors."""
    for old, new in [("", ""), ("model.", TEXT), ("language_model.model.", TEXT), ("language_model.", TEXT), ("visual.", VISION)]:
        if name.startswith(old) and new + name[len(old):] in base:
            return new + name[len(old):]
    return name


def to_f32(x: np.ndarray, kind: str) -> np.ndarray:
    return (x.astype("<u4") << 16).view("<f4") if kind == "BF16" else x.astype("<f4")


def to_bf16(x: np.ndarray) -> np.ndarray:
    """The nearest BF16 numbers; halfway goes to the even one."""
    bits = x.view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def to(x: np.ndarray, kind: str, wanted: str) -> np.ndarray:
    if kind == wanted:
        return x
    x = to_f32(x, kind)
    if wanted == "BF16":
        return to_bf16(x)
    with np.errstate(over="ignore"):
        return x.astype(KINDS[wanted])


def bits(x: np.ndarray) -> np.ndarray:
    return x.view(f"<u{x.dtype.itemsize}")


def fitted(name: str, ours: Tensor, theirs: Tensor, count: collections.Counter):
    """Their values in our format, piece by piece."""
    for i in range(0, len(ours.data), CHUNK):
        a, b = np.array(ours.data[i:i + CHUNK]), np.array(theirs.data[i:i + CHUNK])
        if theirs.kind == ours.kind:
            out = b
        else:
            # A number is unchanged if ours, saved in their format, gives theirs. Then
            # we keep ours: their format may have lost a part of it.
            same = bits(to(a, ours.kind, theirs.kind)) == bits(b)
            if ours.kind == "F32" and not same.all():
                sys.exit(f"{name}: they changed this tensor, and saved it as {theirs.kind}. Our base has F32 there, and edits can't change those.")
            new = to(b, theirs.kind, ours.kind)
            out = np.where(same, a, new)
            if ours.kind == "BF16":
                exact = bits(to_f32(new, "BF16")) == bits(to_f32(b, theirs.kind))
                count["rounded"] += int((~same & ~exact).sum())
        count["changed"] += int((bits(out) != bits(a)).sum())
        yield out


def same_values(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and all(
        np.array_equal(to_f32(np.array(a.data[i:i + CHUNK]), a.kind), to_f32(np.array(b.data[i:i + CHUNK]), b.kind))
        for i in range(0, len(a.data), CHUNK)
    )


def fit(base_folder: Path, folder: Path, out: Path) -> collections.Counter:
    base, count = read(base_folder), collections.Counter()
    theirs, notes = {}, []
    for name, t in read(folder).items():
        ours = our_name(name, base)
        if ours in theirs:
            sys.exit(f"two tensors belong to {ours}")
        theirs[ours] = t
        count["renamed"] += ours != name
    if OUTPUT in theirs and OUTPUT not in base:
        # Our base uses the word table for the output too.
        if WORDS not in theirs or not same_values(theirs[OUTPUT], theirs[WORDS]):
            sys.exit(f"{OUTPUT} differs from the word table. Our base has only one table for both, so this can't be imported.")
        del theirs[OUTPUT]
        notes.append(f"left out {OUTPUT}: the same as the word table")
    problems = [f"{n}: not in our base" for n in theirs if n not in base]
    problems += [f"{n}: missing" for n in base if n not in theirs and not n.startswith(UNUSED)]
    problems += [f"{n}: shape {theirs[n].shape}, ours is {base[n].shape}" for n in base if n in theirs and theirs[n].shape != base[n].shape]
    if problems:
        sys.exit("this isn't a copy of our base model:\n  " + "\n  ".join(problems))

    header, at = {}, 0
    for name, t in base.items():
        size = len(t.data) * t.data.dtype.itemsize
        header[name] = {"dtype": t.kind, "shape": t.shape, "data_offsets": [at, at + size]}
        at += size
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    if out.exists():
        sys.exit(f"{out} is already there")
    out.mkdir(parents=True)
    partial = out / "model.partial"
    try:
        with open(partial, "wb") as f:
            f.write(len(head).to_bytes(8, "little") + head)
            for name, t in base.items():
                if name not in theirs:
                    count["filled in from our base"] += 1
                    for i in range(0, len(t.data), CHUNK):
                        f.write(t.data[i:i + CHUNK].tobytes())
                    continue
                count[f"{theirs[name].kind} instead of {t.kind}"] += theirs[name].kind != t.kind
                before = count["changed"]
                for piece in fitted(name, t, theirs[name], count):
                    f.write(piece.tobytes())
                if count["changed"] > before:
                    notes.append(f"{name}: {count['changed'] - before:,} weights differ")
    except BaseException:
        shutil.rmtree(out)
        raise
    partial.rename(out / "model.safetensors")
    # So that import can say which settings differ.
    for path in folder.iterdir():
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt") and "safetensors" not in path.name:
            shutil.copy(path, out)
    print("\n".join(notes))
    for what, n in count.items():
        if n and what not in ("changed", "rounded"):
            print(f"tensors, {what}: {n}")
    print(f"weights that differ from our base: {count['changed']:,}")
    if count["rounded"]:
        print(f"of these, rounded to fit into BF16: {count['rounded']:,}. The import isn't an exact copy of their model.")
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[2] / "models/base")
    a = p.parse_args()
    fit(a.base, a.folder, a.out)
