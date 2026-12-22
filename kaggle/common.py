# Shared start of every Kaggle job (kaggle/job.py puts it in front of run.py).
import base64, hashlib, io, json, os, pathlib, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

LLAMA_COMMIT = "1c2adc75f619d05efc5d49ce08eaaa96272ebfa2"  # the version llama-cpp-sys-4 0.12.0 bundles
MODEL, REVISION = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
CONVERTER_NEEDS = "transformers==4.57.6 sentencepiece"  # what llama.cpp's converter imports
CUDA = "/usr/local/cuda-13.0"  # the version Kaggle's GPU machines ship
WORK = pathlib.Path("/kaggle/working")  # whatever is left here becomes the job's output
TMP = pathlib.Path("/tmp/zerograd")
TMP.mkdir(parents=True, exist_ok=True)
RESULTS = {"seconds": {}}


def save_results():
    (WORK / "results.json").write_text(json.dumps(RESULTS, indent=2))


def sh(cmd, step=None, **kw):
    """Runs a shell command and stops the job if it fails. `step` records its duration."""
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    subprocess.run(["bash", "-eo", "pipefail", "-c", cmd], check=True, **kw)
    if step:
        RESULTS["seconds"][step] = round(time.time() - t0, 1)
        print(f"== {step}: {RESULTS['seconds'][step]} s", flush=True)
        save_results()


def together(*jobs):
    """Runs functions at the same time; an error in any of them stops the job."""
    with ThreadPoolExecutor(len(jobs)) as pool:
        for f in [pool.submit(j) for j in jobs]:
            f.result()


def sha256(path):
    with open(path, "rb") as f:
        return "sha256:" + hashlib.file_digest(f, "sha256").hexdigest()


def find_input(name):
    """Finds a file among the attached outputs of earlier jobs."""
    hits = sorted(pathlib.Path("/kaggle/input").rglob(name))
    assert len(hits) == 1, f"{name}: expected one match in /kaggle/input, found {hits}"
    return hits[0]


def llama_source():
    """Downloads llama.cpp at the pinned commit and checks that it is that commit."""
    data = urllib.request.urlopen(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_COMMIT}").read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert tar.pax_headers.get("comment") == LLAMA_COMMIT, tar.pax_headers
        tar.extractall(TMP, filter="data")
    (TMP / f"llama.cpp-{LLAMA_COMMIT}").rename(TMP / "llama.cpp")


def install_cuda():
    """Installs the CUDA compiler from NVIDIA's Ubuntu repository (CPU machines have none)."""
    sh(
        "curl -fsSLo /tmp/keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"
        " && dpkg -i /tmp/keyring.deb && apt-get update -qq"
        " && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends"
        " cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-driver-dev-13-0 libcublas-dev-13-0 libclang-dev > /tmp/apt.log 2>&1"
        " || (tail -30 /tmp/apt.log; false)",
        "install CUDA compiler",
    )
    os.environ["PATH"] = f"{CUDA}/bin:" + os.environ["PATH"]
    os.environ["CUDA_PATH"] = CUDA
    os.environ["CUDACXX"] = f"{CUDA}/bin/nvcc"
    sh("nvcc --version | tail -2")
