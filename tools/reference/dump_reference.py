"""Save reference numbers from the official Qwen3.5 code (Hugging Face transformers).

Usage:
    python dump_reference.py --model <folder or hub id> [--revision <sha>] --out reference/<name> [--limit N]

For each prompt p in prompts.json (next to this script) it writes, to
<out>/ref.safetensors:
    p<p>/ids     I64 [n]       token ids, from the official tokenizer
    p<p>/logits  F32 [vocab]   logits at the last position
    p<p>/h3, p<p>/h15, p<p>/h19
                 F32 [n, 1024] output of decoder layer 3, 15, 19 (counted from 0)

and to <out>/ref.json: the prompts, the model files' fingerprints, the library
versions, notes on how the numbers were taken, and chat_examples (two questions
rendered by the official chat template with thinking on).

How the layer outputs are taken: a forward hook on each decoder layer records
exactly what that layer returns (before the final norm). The script also asks
for output_hidden_states and records in ref.json whether hidden_states[L + 1]
equals the hook's value, so the two conventions can't be confused later.

The model runs in float32 on the CPU, one prompt at a time, without a cache.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch

LAYERS = (3, 15, 19)
HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def resolve_model_dir(model: str, revision: str | None) -> Path:
    """A local folder is used as is; anything else is downloaded from the hub."""
    p = Path(model)
    if p.is_dir():
        if revision:
            sys.exit("--revision only applies to a hub id, not a local folder")
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="only the first N prompts (for a quick test run)")
    args = ap.parse_args()

    import transformers
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists and is not empty; reference outputs are never overwritten")
    out.mkdir(parents=True, exist_ok=True)

    spec = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    prompts = spec["prompts"][: args.limit] if args.limit else spec["prompts"]

    model_dir = resolve_model_dir(args.model, args.revision)
    files = {
        f.name: sha256_file(f)
        for f in sorted(model_dir.iterdir())
        if f.is_file() and not f.name.startswith(".")
    }
    print(f"model folder: {model_dir} ({len(files)} files)", flush=True)

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, device_map="cpu")
    model.eval()
    layers = model.model.language_model.layers
    assert len(layers) == 24, f"expected 24 decoder layers, found {len(layers)}"

    captured: dict[int, torch.Tensor] = {}

    def hook_for(index: int):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            captured[index] = value.detach().clone()

        return hook

    handles = [layers[L].register_forward_hook(hook_for(L)) for L in LAYERS]

    tensors: dict[str, torch.Tensor] = {}
    hidden_state_check = []
    for p, prompt in enumerate(prompts):
        enc = tokenizer(prompt["text"], add_special_tokens=False, return_tensors="pt")
        ids = enc["input_ids"]
        captured.clear()
        result = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        logits = result.logits[0, -1].float()

        tensors[f"p{p}/ids"] = ids[0].to(torch.int64).contiguous()
        tensors[f"p{p}/logits"] = logits.contiguous()
        same = {}
        for L in LAYERS:
            h = captured[L][0].float().contiguous()
            tensors[f"p{p}/h{L}"] = h
            hs = result.hidden_states
            if hs is not None and len(hs) > L + 1:
                same[L] = bool(torch.equal(hs[L + 1][0].float(), h))
            else:
                same[L] = None
        hidden_state_check.append(same)
        top = int(torch.argmax(logits))
        print(
            f"p{p:<2} {prompt['kind']:<11} n={ids.shape[1]:<4} top1={top} {tokenizer.decode([top])!r}",
            flush=True,
        )

    for h in handles:
        h.remove()

    chat_examples = [
        {
            "question": q,
            "rendered": tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=False,
            ),
        }
        for q in spec["chat_examples"]
    ]

    save_file(tensors, str(out / "ref.safetensors"))
    meta = {
        "model": args.model,
        "revision": args.revision,
        "model_files": files,
        "prompts": prompts,
        "layers": list(LAYERS),
        "chat_examples": chat_examples,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "notes": {
            "dtype": "float32 on the CPU, one prompt at a time, use_cache=False",
            "ids": "tokenizer(text, add_special_tokens=False); special tokens written in the text are parsed as special",
            "h<L>": "output of decoder layer L (from 0), via a forward hook, before the final norm",
            "logits": "last position only",
            "hidden_states[L+1] equals hook": hidden_state_check,
            "threads": torch.get_num_threads(),
        },
    }
    (out / "ref.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out / 'ref.safetensors'} and {out / 'ref.json'} ({len(prompts)} prompts)", flush=True)


if __name__ == "__main__":
    main()
