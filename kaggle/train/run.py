# Trains the weights that `zerograd job make train` lists, on 2 x T4: each GPU
# takes the next training from the list. job.py puts the job's files into JOB.
# Output: run/ (the run folder: a patch and a log per training, and the saved
# state of those that didn't finish) and results.json.
import hashlib, json, os, pathlib, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

NEEDS = "transformers==5.27.1 safetensors==0.8.0"  # Kaggle's own PyTorch is used
GPUS = [0, 1]
SPARE = 1.1  # trainings of the same kind don't all take equally long


def fingerprint(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(folder, expected, what):
    """Stops if a file isn't the one that the laptop recorded."""
    for name, wanted in expected.items():
        if not (folder / name).is_file() or fingerprint(folder / name) != wanted:
            sys.exit(f"{name} is not {what}")


def next_training(waiting, seconds, started, left, whole):
    """The first training that can still finish in the time that is left, going by
    those of the same way that are done. One that has already begun goes on in any
    case, because its state is kept. So does one that is too long for a whole job:
    waiting for more time would be for nothing."""
    if left <= min(300, whole / 20):  # loading the model alone takes a minute
        return None
    for t in waiting:
        need = SPARE * max(seconds.get(t["way"], []), default=0)
        if need <= left or need > whole or t["name"] in started:
            return t
    return None


def result_files(name):
    return [f"{name}.safetensors", f"{name}.json"]


def train_all(job, base, run_dir, minutes, extra):
    """Works through the list. Returns what became of each training, by name."""
    trainings = json.loads((job / "trainings.json").read_text(encoding="utf-8"))
    whole = 60 * minutes
    deadline = time.time() + whole
    waiting, started, seconds, outcome = [], set(), {}, {}
    for t in trainings:
        patch, log = (run_dir / f for f in result_files(t["name"]))
        if patch.exists() and log.exists():
            outcome[t["name"]] = "done earlier"
            took = json.loads(log.read_text(encoding="utf-8")).get("seconds")
            if isinstance(took, (int, float)):
                seconds.setdefault(t["way"], []).append(took)
        else:
            waiting.append(t)
            outcome[t["name"]] = "not started"
            if (run_dir / f"{t['name']}.state.pt").exists():
                started.add(t["name"])
                outcome[t["name"]] = "not continued; its state is kept"
    waiting.sort(key=lambda t: t["name"] not in started)  # those that have begun go first
    lock = threading.Lock()

    def train(t, gpu):
        name, last = t["name"], []
        command = [
            sys.executable, str(job / "train.py"), "--base", str(base), "--examples", str(job / "examples.jsonl"),
            "--list", str(job / "trainings.json"), "--name", name, "--out", str(run_dir),
            "--device", "cuda:0", "--deadline", str(int(deadline)), "--shared", str(job.parent / "shared"), *extra,
        ]
        print(f"== GPU {gpu}: {name}", flush=True)
        # Each program sees only its own GPU, and calls it cuda:0.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        t0 = time.time()
        p = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(f"[{name}] {line}", end="", flush=True)
            last = (last + [line.rstrip()])[-10:]
        code, took = p.wait(), time.time() - t0
        there = [(run_dir / f).exists() for f in result_files(name)]
        state = run_dir / f"{name}.state.pt"
        with lock:
            if code == 0 and all(there):
                outcome[name] = f"done in {took:.0f} s"
                state.unlink(missing_ok=True)
                if name not in started:  # otherwise this was only a part of it
                    seconds.setdefault(t["way"], []).append(took)
                return
            for f in result_files(name):
                (run_dir / f).unlink(missing_ok=True)
            if code == 3 and state.exists():
                outcome[name] = "stopped; its state is saved"
            else:
                outcome[name] = "\n    ".join([f"failed (exit code {code}), its last lines:", *last])

    def work(gpu):
        while True:
            with lock:
                t = next_training(waiting, seconds, started, deadline - time.time(), whole)
                if t is None:
                    return
                waiting.remove(t)
            train(t, gpu)

    with ThreadPoolExecutor(len(GPUS)) as pool:
        for f in [pool.submit(work, gpu) for gpu in GPUS]:
            f.result()
    return outcome


def finish(run_dir, names):
    """Does what `finish` in crates/zerograd/src/run.rs does: lists the results in
    run.json and marks the run as finished. Without any result it stays unfinished."""
    ours = {f for n in names for f in [*result_files(n), f"{n}.state.pt"]}
    for f in run_dir.iterdir():
        if f.name != "run.json" and f.name not in ours:
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record["outputs"] = {f.name: fingerprint(f) for f in sorted(run_dir.iterdir()) if f.name != "run.json"}
    if record["outputs"]:
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        partial = run_dir.parent / "run.json.partial"
        partial.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        partial.replace(run_dir / "run.json")


def prepare(job, base):
    """Downloads the model and the packages."""
    def model():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=base)

    t0 = time.time()
    model()  # before the packages: they may replace huggingface_hub
    check_files(base, json.loads((job / "base.json").read_text())["files"], "the base model's")
    sh(f"{sys.executable} -m pip install -q {NEEDS}")
    RESULTS["seconds"]["download"] = round(time.time() - t0, 1)


def main():
    job, base, run_dir = TMP / "job", TMP / "base", WORK / "run"
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(JOB))) as tar:
        tar.extractall(job, filter="data")
    spec = json.loads((job / "spec.json").read_text(encoding="utf-8"))
    if spec["big"]:
        take_big(spec, find_input("inputs.bin"), job)
    RESULTS["job"] = job_id(job)
    save_results()
    check_files(job, spec["inputs"], "the file that `job make` recorded")

    # The run folder is the output folder, so results are safe as soon as they are written.
    run_dir.mkdir()
    shutil.copy(job / "run.json", run_dir)
    if (job / "earlier").exists():
        shutil.copytree(job / "earlier", run_dir, dirs_exist_ok=True)
    prepare(job, base)

    t0 = time.time()
    outcome = train_all(job, base, run_dir, spec["max_minutes"], spec["command"][1:])
    finish(run_dir, outcome)
    report = [f"{name}: {what}\n" for name, what in outcome.items()]
    if any(not what.startswith("done") for what in outcome.values()):
        report.append(f"go on with: zerograd job make train ... --resume {spec['run_id']} (if the list or the examples were wrong, make a new run instead)\n")
    print("".join(report), flush=True)
    RESULTS["exit"] = int(any(what.startswith("failed") for what in outcome.values()))
    RESULTS["report"] = "".join(report)
    RESULTS["seconds"]["run"] = round(time.time() - t0, 1)
    save_results()


if __name__ == "__main__":
    main()
