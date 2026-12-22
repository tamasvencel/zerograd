"""Send one of the jobs in this folder to Kaggle, wait for it, read its log.

Usage (from the repository root, with tools/.venv/Scripts/python):
    kaggle/job.py push build-llama     submit kaggle/build-llama/run.py
    kaggle/job.py wait build-llama     wait until it ends (exit code 1 if it failed)
    kaggle/job.py log build-llama      print its log as plain text
    kaggle/job.py fetch gpu-check [regex]   download its output files
    kaggle/job.py source               print the fingerprint of the source code

The folder `run` is for runs made by `zerograd job make`, and needs the run's id.
`zerograd job push|status|fetch <run-id>` call these:
    kaggle/job.py push|wait|status|log run <run-id>
    kaggle/job.py fetch run <run-id> <folder>

Each job folder holds run.py and job.json:
    slug       name of the private Kaggle notebook
    gpu        true = 2 x T4, false = CPU only (uses no GPU quota)
    source     true = carry the project source along
    inputs     slugs of jobs whose output files this one reads
    timeout    seconds after which Kaggle stops it

Kaggle runs one single file, so push builds it: common.py + the source (or the
run's job folder) as a packed archive + run.py. Only the paths in SOURCE_PATHS and
runs/<run-id>/job/ are ever sent, so .env, models and references can't be uploaded. Downloads go to reference/kaggle/<job>/,
which git ignores.
"""

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "reference" / "kaggle"
SOURCE_PATHS = ["Cargo.toml", "Cargo.lock", "crates", "edits", "releases", "models/base.json", "vendor", "kaggle"]
MAX_SCRIPT = 1_000_000  # characters; Kaggle refuses bigger scripts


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
    return packed(ROOT, sorted(set(listed.split("\0")) - {""}))


def job_archive(run_id: str) -> str:
    folder = ROOT / "runs" / run_id / "job"
    return packed(folder, sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()))


def packed(folder: Path, names: list[str]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            data = (folder / name).read_bytes()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def source_fingerprint() -> str:
    """The same value as `source_fingerprint` in crates/zerograd/src/job.rs."""
    files = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    files += [p for d in ("crates", "vendor") for p in (ROOT / d).rglob("*") if p.is_file()]
    lines = ""
    for name, path in sorted((p.relative_to(ROOT).as_posix(), p) for p in files):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        lines += f"{name} sha256:{hashlib.sha256(data).hexdigest()}\n"
    return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def check_programs(run_id: str) -> None:
    """Refuses to spend GPU time if Kaggle's programs are from other source code. run.py checks again."""
    wanted = json.loads((ROOT / "runs" / run_id / "job" / "spec.json").read_text(encoding="utf-8"))["source"]
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("kernels", "output", f"{user()}/zerograd-build-rust", "-p", tmp, "-o", "--file-pattern", r"results\.json")
        found = [json.loads(p.read_text()).get("source") for p in Path(tmp).rglob("results.json")]
    if found != [wanted]:
        sys.exit(f"Kaggle's programs were built from source {found}, but this job needs {wanted}.\nBuild them again: python kaggle/job.py push build-rust")


def push(job: str, spec: dict, run_id: str | None = None) -> None:
    script = (HERE / "common.py").read_text(encoding="utf-8")
    if spec.get("source"):
        script += f'\nSOURCE = "{source_archive()}"\n'
    if run_id:
        check_programs(run_id)
        script += f'\nJOB = "{job_archive(run_id)}"\n'
    script += "\n" + (HERE / job / "run.py").read_text(encoding="utf-8")
    if len(script) > MAX_SCRIPT:
        sys.exit(f"the job's script has {len(script)} characters; Kaggle takes at most {MAX_SCRIPT}")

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


def status_of(ref: str) -> str:
    return kaggle("kernels", "status", ref).strip().splitlines()[-1]


def wait(ref: str) -> None:
    while True:
        status = status_of(ref)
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
    if sys.argv[1:] == ["source"]:
        return print(source_fingerprint())
    if len(sys.argv) < 3 or sys.argv[1] not in ("push", "wait", "status", "log", "fetch"):
        sys.exit(__doc__)
    command, job, more = sys.argv[1], sys.argv[2], sys.argv[3:]
    spec = json.loads((HERE / job / "job.json").read_text(encoding="utf-8"))
    run_id = None
    if job == "run":
        run_id = more.pop(0) if more else sys.exit(__doc__)
        made = json.loads((ROOT / "runs" / run_id / "job" / "spec.json").read_text(encoding="utf-8"))
        # Half an hour for downloads and conversion, half an hour to spare.
        spec |= {"slug": f"zerograd-{run_id}", "timeout": 60 * (made["max_minutes"] + 60)}
    if command == "push":
        return push(job, spec, run_id)
    ref = f"{user()}/{spec['slug']}"
    if command == "wait":
        wait(ref)
    elif command == "status":
        print(status_of(ref))
    elif command == "log":
        log(ref)
    else:
        folder = more.pop(0) if run_id and more else str(OUT / (run_id or job))
        args = ["kernels", "output", ref, "-p", folder, "-o"]
        if more:
            args += ["--file-pattern", more[0]]
        print(kaggle(*args).strip()[-500:])


if __name__ == "__main__":
    main()
