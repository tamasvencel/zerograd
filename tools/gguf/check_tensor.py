"""Print the values an S4 round-trip edit touched, straight from a GGUF file.

Usage:
    python tools/gguf/check_tensor.py <file.gguf> <tensor> [--diff <other.gguf>]

Prints the stored shape, column 7 of rows 0-3, the value at row 3 / column 100,
and with --diff the number of elements whose stored bits differ from the other
file. Element (r, c) of a [rows, cols] weight is flat index r * cols + c in both
safetensors and GGUF (GGUF lists the shape reversed: ne0 = cols, ne1 = rows).

Plan 1, Task 11 (spike S4). Reads with llama.cpp's own gguf-py (GGUFReader).
"""

import argparse
import sys

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType


def load(path: str, name: str):
    """Returns (ggml type, ne list, flat raw-bits array, flat float32 array)."""
    reader = GGUFReader(path)
    for t in reader.tensors:
        if t.name == name:
            break
    else:
        sys.exit(f"{path}: no tensor named {name!r}")
    ne = [int(x) for x in t.shape]  # ggml order: ne0 (fastest) first
    raw = np.asarray(t.data).reshape(-1)
    if t.tensor_type == GGMLQuantizationType.F32:
        bits = raw.view(np.uint32)
        values = raw.view(np.float32)
    elif t.tensor_type == GGMLQuantizationType.F16:
        bits = raw.view(np.uint16)
        values = raw.view(np.float16).astype(np.float32)
    elif t.tensor_type == GGMLQuantizationType.BF16:
        # gguf-py hands BF16 over as raw bytes; a BF16 value is the top half of an f32.
        bits = raw.view(np.uint16)
        values = (bits.astype(np.uint32) << 16).view(np.float32)
    else:
        sys.exit(f"{name}: type {t.tensor_type.name} is not supported by this check")
    return t.tensor_type, ne, bits, values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("tensor")
    ap.add_argument("--diff", metavar="OTHER_GGUF")
    args = ap.parse_args()

    ty, ne, bits, values = load(args.gguf, args.tensor)
    cols = ne[0]
    rows = values.size // cols
    print(f"{args.tensor}: type {ty.name}, ne {ne} (= [{rows} rows, {cols} cols])")
    print("column 7, rows 0-3:", [float(values[r * cols + 7]) for r in range(4)])
    print("row 3, column 100:", float(values[3 * cols + 100]))
    print("column 7, all rows zero:", bool(np.all(values[7::cols] == 0.0)))

    if args.diff:
        ty2, ne2, bits2, _ = load(args.diff, args.tensor)
        if (ty2, ne2) != (ty, ne):
            sys.exit(f"--diff: {args.diff} stores {args.tensor} as {ty2.name} {ne2}, not {ty.name} {ne}")
        changed = np.flatnonzero(bits != bits2)
        print(f"elements that differ from {args.diff}: {changed.size}")
        if changed.size:
            cols_hit = sorted(set(int(k % cols) for k in changed))
            print(f"  in columns: {cols_hit[:10]}{' ...' if len(cols_hit) > 10 else ''}")


if __name__ == "__main__":
    main()
