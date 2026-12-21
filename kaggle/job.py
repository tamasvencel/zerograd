"""Send one of the jobs in this folder to Kaggle, wait for it, read its log.

Usage (from the repository root, with tools/.venv/Scripts/python):
    kaggle/job.py push build-llama     submit kaggle/build-llama/run.py
    kaggle/job.py wait build-llama     wait until it ends (exit code 1 if it failed)
    kaggle/job.py log build-llama      print its log as plain text
    kaggle/job.py fetch gpu-check [regex]   download its output files

Each job folder holds run.py and job.json:
    slug       name of the private Kaggle notebook
    gpu        true = 2 x T4, false = CPU only (uses no GPU quota)
    source     true = carry the project source along
    inputs     slugs of jobs whose output files this one reads
    timeout    seconds after which Kaggle stops it

Kaggle runs one single file, so push builds it: common.py + the source as a
packed archive + run.py. Only the paths in SOURCE_PATHS are ever sent, so .env,
models and references can't be uploaded. Downloads go to reference/kaggle/<job>/,
which git ignores.
"""

import base64
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "reference" / "kaggle"
SOURCE_PATHS = ["Cargo.toml", "Cargo.lock", "crates", "edits", "releases", "models/base.json", "spikes/s1-llama", "vendor"]


def kaggle(*args: str) -> str:
    r = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "tools" / "kg.py"), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    if r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout


def user() -> str:
    m = re.search(r"- username: (\S+)", kaggle("config", "view"))
    return m.group(1) if m else sys.exit("could not read the Kaggle user name")


def source_archive() -> str:
    """The files git tracks (or would track) under SOURCE_PATHS, as base64 tar.xz."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *SOURCE_PATHS],
        cwd=ROOT, capture_output=True, check=True,
    ).stdout.decode("utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for name in sorted(set(listed.split("\0")) - {""}):
            info = tarfile.TarInfo(name)
            data = (ROOT / name).read_bytes()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def push(job: str, spec: dict) -> None:
    script = (HERE / "common.py").read_text(encoding="utf-8")
    if spec.get("source"):
        script += f'\nSOURCE = "{source_archive()}"\n'
    script += "\n" + (HERE / job / "run.py").read_text(encoding="utf-8")

    who = user()
    folder = OUT / "jobs" / job
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(script, encoding="utf-8", newline="\n")
    meta = {
        "id": f"{who}/{spec['slug']}",
        "title": spec["slug"],
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_internet": True,
        "kernel_sources": [f"{who}/{s}" for s in spec.get("inputs", [])],
        "dataset_sources": [],
        "competition_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    args = ["kernels", "push", "-p", str(folder), "-t", str(spec["timeout"])]
    if spec["gpu"]:
        args += ["--accelerator", "NvidiaTeslaT4"]
    print(f"script: {len(script) / 1024:.0f} KB")
    print(kaggle(*args).strip())


def wait(ref: str) -> None:
    while True:
        status = kaggle("kernels", "status", ref).strip().splitlines()[-1]
        if not re.search("RUNNING|QUEUED|NEW_SCRIPT", status):
            print(status)
            sys.exit(0 if "COMPLETE" in status else 1)
        time.sleep(15)


def log(ref: str) -> None:
    text = kaggle("kernels", "logs", ref)
    try:
        text = "".join(e["data"] for e in json.loads(text))
    except json.JSONDecodeError:
        pass
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in ("push", "wait", "log", "fetch"):
        sys.exit(__doc__)
    command, job = sys.argv[1], sys.argv[2]
    spec = json.loads((HERE / job / "job.json").read_text(encoding="utf-8"))
    if command == "push":
        return push(job, spec)
    ref = f"{user()}/{spec['slug']}"
    if command == "wait":
        wait(ref)
    elif command == "log":
        log(ref)
    else:
        args = ["kernels", "output", ref, "-p", str(OUT / job), "-o"]
        if len(sys.argv) > 3:
            args += ["--file-pattern", sys.argv[3]]
        print(kaggle(*args).strip()[-500:])


if __name__ == "__main__":
    main()
