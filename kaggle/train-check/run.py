# Runs on 2 x T4. Can they train this model? (Plan 6, Task 1)
# Step 3: seconds and memory per example at four lengths, on made-up text, with
# 64 random columns of the first layer's down_proj as places. GPU 0 uses the plain
# PyTorch code, GPU 1 the faster package fla.
# (Step 5, two short trainings, goes through `zerograd job make train`.)
# Output: results.json, and one folder per measurement.
FLA = "0.6.2"
DOWN = "model.language_model.layers.0.mlp.down_proj.weight"

SRC, BASE, FLA_FOLDER = TMP / "src", TMP / "base", TMP / "fla"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE))) as tar:
    tar.extractall(SRC, filter="data")
TRAIN = SRC / "tools/train"
assert (TRAIN / "train.py").exists(), "job.py didn't send tools/train: add it to SOURCE_PATHS"


def attempt(name, f):
    """One failed part must not lose the others' results."""
    t0 = time.time()
    try:
        RESULTS[name] = f()
    except Exception as e:
        RESULTS[name] = {"error": str(e)[-1500:]}
    RESULTS["seconds"][name] = round(time.time() - t0, 1)
    print(f"== {name}: {json.dumps(RESULTS[name])}", flush=True)
    save_results()


def model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=BASE)


def program(gpu, args, name, fla=False):
    """Runs a Python program on one GPU. Its output goes to a file, and the end of it to the log."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false"}
    if fla:
        env["PYTHONPATH"] = str(FLA_FOLDER)
    r = subprocess.run([sys.executable, *map(str, args)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    (WORK / f"{name}.txt").write_text(r.stdout)
    print(f"== {name}: exit {r.returncode}\n" + "\n".join(r.stdout.splitlines()[-25:]), flush=True)
    return r


def measure(gpu, name, fla=False):
    r = program(gpu, [SRC / "kaggle/train-check/measure.py", TRAIN, BASE, TMP / "places.safetensors", WORK / name, "cuda:0", "2048,5500,8000,10000"], name, fla)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-1500:])
    return json.loads((WORK / name / "measured.json").read_text())


def with_fla():
    # Into a folder of its own, so that the other measurement doesn't see it. The package `fla`
    # is called flash-linear-attention on PyPI. --no-deps keeps Kaggle's PyTorch.
    sh(f"{sys.executable} -m pip install -q --no-deps --target {FLA_FOLDER} flash-linear-attention=={FLA} fla-core=={FLA} einops")
    if subprocess.run([sys.executable, "-c", "import triton"], capture_output=True).returncode:
        sh(f"{sys.executable} -m pip install -q --no-deps --target {FLA_FOLDER} 'triton>=3.3'")
    measured = measure(1, "with fla", fla=True)
    if not measured["versions"]["fla"]:
        why = subprocess.run([sys.executable, "-c", "from fla.ops.gated_delta_rule import chunk_gated_delta_rule"], capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": str(FLA_FOLDER)}).stderr
        raise RuntimeError("fla couldn't be loaded, so this measured the plain code: " + why[-800:])
    return measured


def difference():
    """How far the results with fla are from those without."""
    import torch
    a, b = (torch.load(WORK / n / "numbers.pt", weights_only=True) for n in ("plain", "with fla"))
    out = {"allowed for scores (refcheck)": 0.02}
    for name in sorted(a.keys() & b.keys()):
        x, y = a[name].double(), b[name].double()
        out[name] = {"largest difference": float((x - y).abs().max()), "relative": float((x - y).norm() / x.norm()),
                     "cosine": float(torch.dot(x, y) / (x.norm() * y.norm()))}
    return out


together(model, lambda: sh(f"{sys.executable} -m pip install -q -r {TRAIN}/requirements.txt", "install transformers"))


def places():
    import torch
    from safetensors.torch import save_file
    rows, width = 1024, 3584
    columns = torch.randperm(width, generator=torch.Generator().manual_seed(1))[:64].sort().values
    save_file({f"{DOWN}/idx": (torch.arange(rows)[:, None] * width + columns).flatten().to(torch.uint64)}, TMP / "places.safetensors")


places()
together(lambda: attempt("plain", lambda: measure(0, "plain")), lambda: attempt("with fla", with_fla))
attempt("difference with fla", difference)
