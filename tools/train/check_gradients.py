"""Are PyTorch's gradients through this model right? Compares them with gradients
measured by changing weights slightly and computing the goal again.

Usage (about 3 GB of memory, a few minutes on a CPU):
    python check_gradients.py <base folder>

Uses the real model and about 200 tokens of made-up text, with both goals of
train.py, and layers computed twice as in training. For each tensor it changes the
two single weights with the largest gradients, and then all listed weights at once
along the gradient, where rounding errors matter less.
"""

import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

import train

LAYERS = "model.language_model.layers."
TENSORS = ["0.mlp.down_proj.weight", "0.linear_attn.in_proj_qkv.weight", "0.linear_attn.conv1d.weight", "0.linear_attn.in_proj_a.weight",
           "9.linear_attn.out_proj.weight", "11.self_attn.q_proj.weight", "23.mlp.down_proj.weight"]
PROMPT = "<|im_start|>user\nA shop sells pens in packs of 6. How many packs do I need for 45 pens?<|im_end|>\n<|im_start|>assistant\n<think>\n"
ANSWER = ("Let me work this out. One pack holds 6 pens, so 7 packs hold 42 pens and 8 packs hold 48 pens. With 7 packs I would be 3 pens short, "
          "so I need 8 packs, and 3 pens are left over. Let me check that again. 6 times 7 is 42, which is less than 45. 6 times 8 is 48, which is "
          "at least 45. So 8 is the smallest number that works. The question asks for whole packs, because the shop doesn't open them. "
          "I could also divide: 45 divided by 6 is 7.5, and rounding up gives 8. Both ways give the same number. "
          "Let me check that")


def main():
    base = Path(sys.argv[1])
    torch.manual_seed(1)
    names = [LAYERS + t for t in TENSORS]
    places = {}
    for name in names:
        shape = train.base_tensor(base, name).shape
        rows, width = shape[0], shape[1:].numel()
        columns = torch.randperm(width)[:64].sort().values
        places[f"{name}/idx"] = (torch.arange(rows)[:, None] * width + columns).flatten().to(torch.uint64)
    model = train.load_model(base, "cpu")
    tokenizer = train.AutoTokenizer.from_pretrained(base)
    with tempfile.TemporaryDirectory() as folder:
        save_file(places, Path(folder) / "places.safetensors")
        changes = train.Changes(model, base, Path(folder) / "places.safetensors")
    prompt, answer = (tokenizer(t, add_special_tokens=False)["input_ids"] for t in (PROMPT, ANSWER))
    example = {"tokens": prompt + answer, "answer": answer, "reject": tokenizer(" again", add_special_tokens=False)["input_ids"][0]}
    print(f"{len(example['tokens'])} tokens")

    plain = model.lm_head(train.last_state(model, example["tokens"]))
    changes.mode = "original"
    print("a change of zero gives the original's scores, bit for bit:", torch.equal(plain, model.lm_head(train.last_state(model, example["tokens"]))))
    changes.mode = "training"
    del plain
    original = train.look_at_original(model, changes, tokenizer, example)
    # Not at zero, because the KL part has no gradient there.
    with torch.no_grad():
        for x in changes.trained.values():
            x.copy_(torch.randn_like(x) * 1e-3)

    goals = {"loop-start": lambda: train.loop_goal(model, changes, example, original), "right-answers": lambda: train.answer_goal(model, example)}
    for way, goal in goals.items():
        for x in changes.trained.values():
            x.grad = None
        value, more = goal()
        value.backward()
        print(f"\n{way}: goal {float(value.detach()):.6f} {more}")

        @torch.no_grad()
        def measured(x, step):
            """The slope along `step`: (goal after it - goal before it) / 2, then with twice the step to see curvature."""
            start, results = x.clone(), []
            for size in (1, 2):
                ends = []
                for sign in (1, -1):
                    x.copy_(start + sign * size * step)
                    ends.append(float(goal()[0]))
                x.copy_(start)
                results.append((ends[0] - ends[1]) / (2 * size))
            return results

        for name in names:
            x = changes.trained[name]
            gradient = x.grad.clone()
            for i in gradient.abs().topk(2).indices.tolist():
                g = float(gradient[i])
                h = min(0.01, 0.002 / abs(g))  # small enough that the goal is nearly a straight line
                step = torch.zeros_like(x)
                step[i] = h
                one, two = (m / h for m in measured(x, step))
                print(f"  {name.removeprefix(LAYERS):34} weight {int(changes.idx[name][i]):<9} PyTorch {g:+.5e}  measured {one:+.5e} (twice the step: {two:+.5e})  off by {abs(one / g - 1):.2%}", flush=True)
            # A step that should move the goal by about 0.01.
            length = float(gradient.norm())
            h = 0.01 / length
            one, two = (m / h for m in measured(x, gradient / length * h))
            print(f"  {name.removeprefix(LAYERS):34} all {len(x):<12} PyTorch {length:+.5e}  measured {one:+.5e} (twice the step: {two:+.5e})  off by {abs(one / length - 1):.2%}", flush=True)


if __name__ == "__main__":
    main()
