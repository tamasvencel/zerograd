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
    kaggle/job.py pack run <run-id> <folder>
A run that trains weights uses the folder `train` by itself. It needs none of our
Rust programs.

`pack` writes the same job into a folder for a rented Linux machine with an NVIDIA
GPU, for when Kaggle has none free: copy the folder there and run `bash start.sh`
in it. Copy its `output` folder back, set ZEROGRAD_RESULTS to where it is, and
`zerograd job fetch <run-id>` takes the results from there instead of from Kaggle.

Each job folder holds run.py and job.json:
    slug       name of the private Kaggle notebook
    gpu        true = 2 x T4, false = CPU only (uses no GPU quota)
    source     true = carry the project source along
    inputs     slugs of jobs whose output files this one reads
    timeout    seconds after which Kaggle stops it

Kaggle runs one single file, so push builds it: common.py + the source (or
jobfiles.py and the run's job folder) as a packed archive + run.py. Files that are too large for that
(`big` in the run's spec.json) go into the private dataset zerograd-inputs. It only
holds the files of the latest such job, so send the next one when that has ended.

Only the paths in SOURCE_PATHS and runs/<run-id>/job/ are ever sent, so .env, models
and references can't be uploaded. Downloads go to reference/kaggle/<job>/, which git
ignores.
"""

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "reference" / "kaggle"
SOURCE_PATHS = ["Cargo.toml", "Cargo.lock", "crates", "edits", "releases/16fe4690ef1b", "models/base.json", "vendor", "kaggle", "tools/train"]
MAX_SCRIPT = 1_000_000  # characters; Kaggle refuses bigger scripts
INPUTS = "zerograd-inputs"  # the private dataset for large files


def run_kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "tools" / "kg.py"), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )


def ask(*args: str) -> str | None:
    """What Kaggle answered, or None if it refused."""
    r = run_kaggle(*args)
    return r.stdout if r.returncode == 0 else None


def kaggle(*args: str) -> str:
    """What Kaggle answered. If it refused, this program ends."""
    r = run_kaggle(*args)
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
    return text(packed(ROOT, sorted(set(listed.split("\0")) - {""})))


def big_files(folder: Path) -> list[str]:
    return sorted(json.loads((folder / "spec.json").read_text(encoding="utf-8")).get("big", {}))


def job_archive(folder: Path) -> str:
    """Everything in a run's job folder except the big files."""
    names = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    return text(packed(folder, sorted(names - set(big_files(folder)))))


def big_archive(folder: Path) -> bytes:
    return packed(folder, big_files(folder), preset=1)  # quicker; these can be hundreds of MB


def text(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def packed(folder: Path, names: list[str], preset: int = 6) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=preset) as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            data = (folder / name).read_bytes()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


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


def check_private(ref: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("datasets", "metadata", ref, "-p", tmp)
        info = json.loads((Path(tmp) / "dataset-metadata.json").read_text(encoding="utf-8"))
    if info.get("info", info).get("isPrivate") is not True:
        sys.exit(f"Kaggle doesn't say that the dataset {ref} is private, so nothing more is sent. Look at its settings on kaggle.com.")


def send_inputs(who: str, data: bytes) -> None:
    """Puts the packed files into the private dataset, and waits until jobs can use it."""
    ref = f"{who}/{INPUTS}"

    def state() -> dict:
        answer = ask("datasets", "status", ref, "--format", "json")
        # Kaggle's tool may print a warning about its version first.
        return json.loads(answer[answer.index("{"):]) if answer else {}

    before = state()
    with tempfile.TemporaryDirectory() as tmp:
        # Kaggle would unpack a file called .tar.xz.
        (Path(tmp) / "inputs.bin").write_bytes(data)
        meta = {"id": ref, "title": INPUTS, "licenses": [{"name": "other"}]}
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"dataset: {len(data) / 1024:.0f} KB")
        if before:
            check_private(ref)
            answer = kaggle("datasets", "version", "-p", tmp, "-m", "inputs of the next job", "-d", "-q")
        else:
            answer = kaggle("datasets", "create", "-p", tmp, "-q")  # private unless told otherwise
    for _ in range(120):
        now = state()
        if now.get("status") == "ready" and now["current_version_number"] > before.get("current_version_number", 0):
            return check_private(ref)
        time.sleep(5)
    sys.exit(f"the dataset {ref} isn't ready after 10 minutes: {state()}\n{answer}")


def job_script(job: str, spec: dict, run_id: str | None = None) -> str:
    """The one file that a job is: see the top of this file."""
    script = (HERE / "common.py").read_text(encoding="utf-8")
    if spec.get("source"):
        script += f'\nSOURCE = "{source_archive()}"\n'
    if run_id:
        folder = ROOT / "runs" / run_id / "job"
        script += "\n" + (HERE / "jobfiles.py").read_text(encoding="utf-8")
        script += f'\nJOB = "{job_archive(folder)}"\n'
    return script + "\n" + (HERE / job / "run.py").read_text(encoding="utf-8")


def pack(job: str, spec: dict, run_id: str, folder: Path) -> None:
    """Writes a job, and the programs it needs, into a folder for a rented machine."""
    if job != "run":
        sys.exit("only jobs that generate or record can be packed")
    if folder.exists():
        sys.exit(f"{folder} already exists")
    check_programs(run_id)
    who = user()
    for name in spec["inputs"]:
        kaggle("kernels", "output", f"{who}/{name}", "-p", str(folder / "input" / name), "-o")
    big = ROOT / "runs" / run_id / "job"
    if big_files(big):
        (folder / "input" / "inputs.bin").write_bytes(big_archive(big))
    (folder / "run.py").write_text(job_script(job, spec, run_id), encoding="utf-8", newline="\n")
    start = (HERE / "start.sh").read_text(encoding="utf-8")
    (folder / "start.sh").write_text(start, encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(f"{folder}: {size / 1e6:.0f} MB")


def take_results(source: Path, folder: Path) -> None:
    """Copies what a rented machine left in `output`. `zerograd job fetch` checks it like Kaggle's."""
    if not (source / "results.json").is_file():
        sys.exit(f"ZEROGRAD_RESULTS is {source}, but there is no results.json in it")
    shutil.copytree(source, folder, dirs_exist_ok=True)


def push(job: str, spec: dict, run_id: str | None = None) -> None:
    if run_id and job == "run":
        check_programs(run_id)
    script = job_script(job, spec, run_id)
    folder, datasets = ROOT / "runs" / str(run_id) / "job", []
    if len(script) > MAX_SCRIPT:
        sys.exit(f"the job's script has {len(script)} characters; Kaggle takes at most {MAX_SCRIPT}")

    who = user()
    if run_id and big_files(folder):
        send_inputs(who, big_archive(folder))
        datasets = [f"{who}/{INPUTS}"]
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
        "dataset_sources": datasets,
        "competition_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    args = ["kernels", "push", "-p", str(folder), "-t", str(spec["timeout"])]
    if spec["gpu"]:
        args += ["--accelerator", "NvidiaTeslaT4"]
    print(f"script: {len(script) / 1024:.0f} KB")
    answer = kaggle(*args).strip()
    print(answer)
    # Kaggle's program ends without an error also when the job wasn't taken, or
    # when it left out an input. Then "wait" and "fetch" would see an older job.
    if "successfully pushed" not in answer or "not valid" in answer:
        sys.exit("Kaggle didn't take the job as it is; see its answer above")


def status_of(ref: str) -> str:
    return kaggle("kernels", "status", ref).strip().splitlines()[-1]


def wait(ref: str) -> None:
    failed = 0
    while True:
        # The internet can drop out for a while during a job of several hours.
        answer = ask("kernels", "status", ref)
        failed = 0 if answer else failed + 1
        if not answer and failed < 240:  # two hours
            time.sleep(30)
            continue
        status = answer.strip().splitlines()[-1] if answer else status_of(ref)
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
    if len(sys.argv) < 3 or sys.argv[1] not in ("push", "wait", "status", "log", "fetch", "pack"):
        sys.exit(__doc__)
    command, job, more = sys.argv[1], sys.argv[2], sys.argv[3:]
    spec = json.loads((HERE / job / "job.json").read_text(encoding="utf-8"))
    run_id = None
    if job == "run":
        run_id = more.pop(0) if more else sys.exit(__doc__)
        made = json.loads((ROOT / "runs" / run_id / "job" / "spec.json").read_text(encoding="utf-8"))
        if made["command"][0] == "train":
            job = "train"
            spec = json.loads((HERE / job / "job.json").read_text(encoding="utf-8"))
        # Half an hour for downloads and conversion, half an hour to spare.
        spec |= {"slug": f"zerograd-{run_id}", "timeout": 60 * (made["max_minutes"] + 60)}
    if command == "push":
        return push(job, spec, run_id)
    if command == "pack":
        if not run_id or not more:
            sys.exit(__doc__)
        return pack(job, spec, run_id, Path(more[0]))
    if command == "fetch" and run_id and more and os.environ.get("ZEROGRAD_RESULTS"):
        return take_results(Path(os.environ["ZEROGRAD_RESULTS"]), Path(more[0]))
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
