"""Rebuild a zerograd release from the base model, in Python, where Rust isn't available (Kaggle).

Usage:
    python apply_patch.py <base folder> <release folder> <out folder>

<release folder> holds release.json and patch.safetensors, as written by
`zerograd apply`. This copies every file of <base folder> to <out folder>,
writes each patched weight after checking that the old value is the expected
one, and then checks that every model file's fingerprint equals the one in
release.json. Any difference stops it with an error, so a successful run means
<out folder> is byte for byte the model `zerograd build` makes.

The patch stores, per tensor, `<name>/idx` (U64 flat indices, ascending),
`<name>/old` and `<name>/new` (BF16 bit patterns).
"""

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def read_header(path: Path) -> tuple[int, dict]:
    """Returns (byte offset where tensor data starts, header dict)."""
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def load_patch(path: Path) -> dict[str, list[tuple[int, int, int]]]:
    """Returns {tensor name: [(flat index, old bits, new bits), ...]}."""
    start, header = read_header(path)
    raw = path.read_bytes()

    def part(name: str, dtype: str, fmt: str) -> list[int]:
        info = header[name]
        if info["dtype"] != dtype or len(info["shape"]) != 1:
            sys.exit(f"patch: {name} must be a 1-D {dtype} tensor")
        a, b = info["data_offsets"]
        count = info["shape"][0]
        return list(struct.unpack(f"<{count}{fmt}", raw[start + a : start + b]))

    out = {}
    for key in header:
        if key.endswith("/idx"):
            name = key[: -len("/idx")]
            idx = part(f"{name}/idx", "U64", "Q")
            old = part(f"{name}/old", "BF16", "H")
            new = part(f"{name}/new", "BF16", "H")
            if not (len(idx) == len(old) == len(new)):
                sys.exit(f"patch: {name}: idx, old and new have different lengths")
            out[name] = list(zip(idx, old, new))
    return out


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    base, release, out = (Path(a) for a in sys.argv[1:])
    meta = json.loads((release / "release.json").read_text(encoding="utf-8"))
    patch = load_patch(release / "patch.safetensors")

    out.mkdir(parents=True, exist_ok=False)
    for f in sorted(base.iterdir()):
        if f.is_file() and not f.name.startswith("."):
            shutil.copyfile(f, out / f.name)  # follows the hub cache's symlinks

    # Find which model file holds each patched tensor, then write the new bits.
    remaining = dict(patch)
    written = 0
    for f in sorted(out.glob("*.safetensors")):
        start, header = read_header(f)
        here = [n for n in remaining if n in header]
        if not here:
            continue
        with f.open("r+b") as fh:
            for name in here:
                info = header[name]
                if info["dtype"] != "BF16":
                    sys.exit(f"{name} is {info['dtype']}, the patch holds BF16")
                count = 1
                for d in info["shape"]:
                    count *= d
                begin = start + info["data_offsets"][0]
                for idx, old, new in remaining.pop(name):
                    if idx >= count:
                        sys.exit(f"{name}: index {idx} is outside {count} elements")
                    fh.seek(begin + 2 * idx)
                    (have,) = struct.unpack("<H", fh.read(2))
                    if have != old:
                        sys.exit(f"{name}[{idx}]: found bits {have:#06x}, the patch expects {old:#06x}")
                    fh.seek(begin + 2 * idx)
                    fh.write(struct.pack("<H", new))
                    written += 1
    if remaining:
        sys.exit(f"tensors not found in any model file: {sorted(remaining)}")
    if written != meta["changed_weights"]:
        sys.exit(f"wrote {written} weights, release.json says {meta['changed_weights']}")

    for name, want in meta["model_files"].items():
        have = sha256_file(out / name)
        if have != want:
            sys.exit(f"{name}: fingerprint {have} differs from the release's {want}")
    print(f"release {meta['id']}: {written} weights written, model files match the release fingerprints")


if __name__ == "__main__":
    main()
