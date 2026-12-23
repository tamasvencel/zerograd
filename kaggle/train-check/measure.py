"""How long does one example take in training, and how much memory? Called by run.py.

Usage: python measure.py <tools/train> <base folder> <places> <out folder> <device> <tokens, e.g. 2048,5500,12000>

Writes <out>/measured.json, and <out>/numbers.pt with scores and gradients, so that
the runs with and without `fla` can be compared. Uses made-up text.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1])
import train

base, places, out, device = sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
lengths = [int(n) for n in sys.argv[6].split(",")]
gpu = device.startswith("cuda")
out.mkdir(parents=True, exist_ok=True)
result, numbers = {"versions": train.versions(device)}, {}
if gpu:
    result["GPU types this PyTorch supports"] = torch.cuda.get_arch_list()
print(json.dumps(result), flush=True)

model = train.load_model(base, device)
tokenizer = train.AutoTokenizer.from_pretrained(base)
changes = train.Changes(model, base, places)
text = "<|im_start|>user\nWhich box holds the most?<|im_end|>\n<|im_start|>assistant\n<think>\n" + "".join(
    f"Note {i}: box {i * 7919 % 1000} holds {i * 31 % 97} items.\n" for i in range(max(lengths) // 8))
ids = tokenizer(text, add_special_tokens=False)["input_ids"]
assert len(ids) > max(lengths)


def timed(f):
    if gpu:
        torch.cuda.synchronize(device)
    started = time.time()
    value = f()
    if gpu:
        torch.cuda.synchronize(device)
    return value, round(time.time() - started, 2)


def fresh():
    with torch.no_grad():
        for x in changes.trained.values():
            x.zero_()
            x.grad = None
    return torch.optim.Adam(changes.trained.values(), lr=1e-4)


def measure(n, way):
    example = {"tokens": ids[:n], "answer": ids[25:n], "reject": ids[n]}
    line, original = {}, None
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if way == "loop-start":
        original, line["seconds, the original once"] = timed(lambda: train.look_at_original(model, changes, tokenizer, example))
    seconds = []
    for attempt in range(3):  # the first one also warms up
        optimizer = fresh()

        def step():
            goal, _ = train.loop_goal(model, changes, example, original) if way == "loop-start" else train.answer_goal(model, example)
            goal.backward()
            optimizer.step()
            return float(goal.detach())

        line["goal"], s = timed(step)
        seconds.append(s)
    line["seconds per step of one example"] = seconds
    if gpu:
        line["peak memory MiB"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        line["reserved by PyTorch MiB"] = round(torch.cuda.max_memory_reserved(device) / 2**20)
    if original:
        z = model.lm_head(original["state"].to(device))
        numbers[f"{n} scores"] = z.detach().float().cpu()
    numbers[f"{n} {way} gradient"] = torch.cat([x.grad.flatten() for x in changes.trained.values()]).cpu()
    return line


for way, n in [("loop-start", n) for n in lengths] + [("right-answers", lengths[len(lengths) // 2])]:
    try:
        line = measure(n, way)
    except torch.cuda.OutOfMemoryError:
        line = {"error": "doesn't fit in memory"}
    result[f"{way}, {n} tokens"] = line
    print(n, way, json.dumps(line), flush=True)
    (out / "measured.json").write_text(json.dumps(result, indent=2))
torch.save(numbers, out / "numbers.pt")
