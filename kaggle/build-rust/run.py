# Builds zerograd with the engine for the T4, runs its ordinary tests, and checks
# that the same edit gives the same bytes here as on the laptop. None of this
# needs a GPU, so it runs on a CPU machine.
# Output: bin/zerograd, results.json (with the fingerprint of the source code).
RELEASE = "16fe4690ef1b"
LAPTOP_F32_GGUF = "sha256:2547c03241251f353b6155617333d1521625b83db9c58dd76a05cc2eec451dd1"

SRC = TMP / "src"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE))) as tar:
    tar.extractall(SRC, filter="data")
RESULTS["source"] = subprocess.run([sys.executable, "kaggle/job.py", "source"], cwd=SRC, check=True, capture_output=True, text=True).stdout.strip()
print("source:", RESULTS["source"], flush=True)
os.environ["ZEROGRAD_PYTHON"] = sys.executable


def rust():
    sh("curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.100.0", "install Rust")


def model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=SRC / "models/base")


together(rust, install_cuda, llama_source, model)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin:") + os.environ["PATH"]
(SRC / "third_party").mkdir()
(TMP / "llama.cpp").rename(SRC / "third_party/llama.cpp")
# The crate has no setting for the CUDA architecture; a toolchain file is how CMake lets us add one.
(TMP / "t4.cmake").write_text('set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "")\n')

together(
    lambda: sh("cargo build --release --locked && cargo test --release --locked 2>&1 | grep -E '^test result|FAILED|panicked'", "build and test zerograd", cwd=SRC),
    lambda: sh(
        "cargo build --release --locked -p zerograd --features engine,cuda --target-dir target/engine",
        "build zerograd with the engine",
        cwd=SRC,
        env={**os.environ, "CMAKE_TOOLCHAIN_FILE": str(TMP / "t4.cmake")},
    ),
    lambda: sh(f"{sys.executable} -m pip install -q {CONVERTER_NEEDS} {SRC}/third_party/llama.cpp/gguf-py"),
)
(WORK / "bin").mkdir()
shutil.copy(SRC / "target/engine/release/zerograd", WORK / "bin")

# ---- Same edit, same bytes? ----
laptop_base = json.loads((SRC / "models/base.json").read_text())
laptop_release = json.loads((SRC / f"releases/{RELEASE}/release.json").read_text())
laptop_patch = (SRC / f"releases/{RELEASE}/patch.safetensors").read_bytes()
Z = SRC / "target/release/zerograd"
sh(f"{Z} base init models/base", "fingerprint the base", cwd=SRC)
here_base = json.loads((SRC / "models/base.json").read_text())

# Build the laptop's release; then forget it and apply the edit file from scratch.
sh(f"{Z} build {RELEASE}", "build the release", cwd=SRC)
built = SRC / "models/built" / RELEASE
built_files = {n: sha256(built / n) for n in laptop_release["model_files"]}
shutil.rmtree(SRC / "releases")
shutil.rmtree(SRC / "models/built")
sh(f"{Z} apply edits/s4-roundtrip.zg", "apply the edit", cwd=SRC)
here_release = json.loads((SRC / f"releases/{RELEASE}/release.json").read_text())
sh(f"{Z} gguf {RELEASE} --format f32", "make the F32 GGUF", cwd=SRC)

RESULTS["determinism"] = {
    "same base id": here_base["id"] == laptop_base["id"],
    "same base files": here_base["files"] == laptop_base["files"],
    "built release has the laptop's model fingerprints": built_files == laptop_release["model_files"],
    "applying the edit gives the same release id": here_release["id"] == laptop_release["id"],
    "applying the edit gives the same patch file": (SRC / f"releases/{RELEASE}/patch.safetensors").read_bytes() == laptop_patch,
    "applying the edit gives the same model files": here_release["model_files"] == laptop_release["model_files"],
    "same F32 GGUF as the laptop": sha256(SRC / f"models/gguf/{RELEASE}-f32.gguf") == LAPTOP_F32_GGUF,
}
save_results()
print(json.dumps(RESULTS, indent=2))
