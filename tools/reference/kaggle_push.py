"""Run dump_reference.py on a Kaggle CPU machine.

Usage (from the repository root):
    tools/.venv/Scripts/python tools/reference/kaggle_push.py --name base \
        --model Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17

    # an edited model: Kaggle downloads the base, rebuilds the release from its
    # patch (apply_patch.py checks every byte), then dumps that
    tools/.venv/Scripts/python tools/reference/kaggle_push.py --name s4 \
        --model Qwen/Qwen3.5-0.8B --revision 2fc0636... --release releases/16fe4690ef1b

Kaggle runs a single script file, so this builds one: it carries the text of
dump_reference.py, apply_patch.py and prompts.json (and, with --release, the
release's release.json and patch.safetensors), writes them out on Kaggle,
installs the pinned transformers, and runs the dump into
/kaggle/working/reference/<name>. The built job is kept in
reference/kaggle-job/ (git ignores /reference/).

Afterwards:
    tools/.venv/Scripts/python tools/kg.py kernels status <user>/zerograd-reference
    tools/.venv/Scripts/python tools/kg.py kernels output <user>/zerograd-reference -p reference/kaggle-output

The Kaggle user name is read from the token, through the kaggle tool.
"""

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KERNEL_SLUG = "zerograd-reference"

TEMPLATE = '''\
# Built by tools/reference/kaggle_push.py. Do not edit: rebuild instead.
import base64, pathlib, subprocess, sys

TEXT_FILES = {text_files}
BINARY_FILES = {binary_files}
DUMP_ARGS = {dump_args}
HUB_MODEL = {hub_model!r}
REVISION = {revision!r}
REBUILD_RELEASE = {rebuild}

tools = pathlib.Path("/kaggle/working/tools/reference")
tools.mkdir(parents=True, exist_ok=True)
for name, text in TEXT_FILES.items():
    (tools / name).write_text(text, encoding="utf-8")
for name, data in BINARY_FILES.items():
    path = tools / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(data))

def run(*args):
    subprocess.run([sys.executable, *args], check=True, cwd="/kaggle/working")

run("-m", "pip", "install", "-q", "transformers=={transformers}")

if REBUILD_RELEASE:
    from huggingface_hub import snapshot_download
    base = snapshot_download(HUB_MODEL, revision=REVISION)
    # Outside /kaggle/working, so the 1.7 GB model isn't saved as job output.
    run(str(tools / "apply_patch.py"), base, str(tools / "release"), "/tmp/zerograd-model")

run(str(tools / "dump_reference.py"), *DUMP_ARGS)
'''


def pinned_transformers() -> str:
    for line in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("transformers=="):
            return line.split("==", 1)[1].strip()
    sys.exit("requirements.txt has no transformers== line")


def kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / "kg.py"), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def kaggle_user() -> str:
    r = kaggle("config", "view")
    for line in r.stdout.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    sys.exit(f"could not read the Kaggle user name:\n{r.stdout}{r.stderr}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output goes to reference/<name> on Kaggle")
    ap.add_argument("--model", required=True, help="hub id of the base model")
    ap.add_argument("--revision")
    ap.add_argument("--release", type=Path, help="release folder to rebuild from the base and dump instead")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    text_files = {
        name: (HERE / name).read_text(encoding="utf-8")
        for name in ("dump_reference.py", "apply_patch.py", "prompts.json")
    }
    binary_files = {}
    if args.release:
        for name in ("release.json", "patch.safetensors"):
            data = (args.release / name).read_bytes()
            binary_files[f"release/{name}"] = base64.b64encode(data).decode("ascii")
        dump_args = ["--model", "/tmp/zerograd-model", "--out", f"reference/{args.name}"]
    else:
        dump_args = ["--model", args.model, "--out", f"reference/{args.name}"]
        if args.revision:
            dump_args += ["--revision", args.revision]
    if args.limit:
        dump_args += ["--limit", str(args.limit)]

    script = TEMPLATE.format(
        text_files=repr(text_files),
        binary_files=repr(binary_files),
        dump_args=repr(dump_args),
        hub_model=args.model,
        revision=args.revision,
        rebuild=bool(args.release),
        transformers=pinned_transformers(),
    )

    user = kaggle_user()
    job = ROOT / "reference" / "kaggle-job"
    job.mkdir(parents=True, exist_ok=True)
    (job / "run.py").write_text(script, encoding="utf-8")
    meta = {
        "id": f"{user}/{KERNEL_SLUG}",
        "title": KERNEL_SLUG,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (job / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    r = kaggle("kernels", "push", "-p", str(job))
    print(r.stdout + r.stderr, end="")
    if r.returncode != 0:
        sys.exit(r.returncode)
    print(f"\nstatus: tools/.venv/Scripts/python tools/kg.py kernels status {user}/{KERNEL_SLUG}")


if __name__ == "__main__":
    main()
