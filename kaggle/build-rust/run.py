# Builds zerograd and the CUDA version of the llama.cpp spike, then checks that
# the same edit gives the same bytes here as on the laptop, and makes the GGUFs
# for the GPU job. None of this needs a GPU, so it runs on a CPU machine.
# Output: bin/, gguf/, results.json.
MODEL, REVISION = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
RELEASE = "16fe4690ef1b"
LAPTOP_F32_GGUF = "sha256:2547c03241251f353b6155617333d1521625b83db9c58dd76a05cc2eec451dd1"
LAPTOP_BF16_GGUF = "sha256:fee27d78487cef421458e776c8a74ae157d50374b82cc15eab028e7519d392ba"

SRC = TMP / "src"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE))) as tar:
    tar.extractall(SRC, filter="data")


def rust():
    sh("curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.100.0", "install Rust")


def model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=SRC / "models/base")


together(rust, install_cuda, llama_source, model)
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin:") + os.environ["PATH"]
# The crate has no setting for the CUDA architecture; a toolchain file is how CMake lets us add one.
(TMP / "t4.cmake").write_text('set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "")\n')

together(
    lambda: sh("cargo build --release --locked && cargo test --release --locked 2>&1 | grep -E '^test result|FAILED|panicked'", "build and test zerograd", cwd=SRC),
    lambda: sh(
        "cargo build --release --locked --no-default-features --features cuda",
        "build spike with CUDA",
        cwd=SRC / "spikes/s1-llama",
        env={**os.environ, "CMAKE_TOOLCHAIN_FILE": str(TMP / "t4.cmake")},
    ),
)
(WORK / "bin").mkdir()
for f in ("target/release/zerograd", "spikes/s1-llama/target/release/s1-llama", "spikes/s1-llama/target/release/compare"):
    shutil.copy(SRC / f, WORK / "bin")

# ---- Same edit, same bytes? ----
laptop_base = json.loads((SRC / "models/base.json").read_text())
laptop_release = json.loads((SRC / f"releases/{RELEASE}/release.json").read_text())
laptop_patch = (SRC / f"releases/{RELEASE}/patch.safetensors").read_bytes()
Z = SRC / "target/release/zerograd"
sh(f"{Z} base init models/base", "fingerprint the base", cwd=SRC)
here_base = json.loads((SRC / "models/base.json").read_text())

# (a) build the laptop's release; (b) forget it and apply the edit file from scratch.
sh(f"{Z} build {RELEASE}", "build the release", cwd=SRC)
built = SRC / "models/built" / RELEASE
built_files = {n: sha256(built / n) for n in laptop_release["model_files"]}
shutil.rmtree(SRC / "releases")
shutil.rmtree(SRC / "models/built")
sh(f"{Z} apply edits/s4-roundtrip.zg", "apply the edit", cwd=SRC)
here_release = json.loads((SRC / f"releases/{RELEASE}/release.json").read_text())

RESULTS["determinism"] = {
    "same base id": here_base["id"] == laptop_base["id"],
    "same base files": here_base["files"] == laptop_base["files"],
    "built release has the laptop's model fingerprints": built_files == laptop_release["model_files"],
    "applying the edit gives the same release id": here_release["id"] == laptop_release["id"],
    "applying the edit gives the same patch file": (SRC / f"releases/{RELEASE}/patch.safetensors").read_bytes() == laptop_patch,
    "applying the edit gives the same model files": here_release["model_files"] == laptop_release["model_files"],
}

# ---- GGUFs for the GPU job ----
sh(f"{sys.executable} -m pip install -q transformers==4.57.6 sentencepiece {TMP}/llama.cpp/gguf-py")
(WORK / "gguf").mkdir()


def convert(kind, folder):
    sh(f"{sys.executable} {TMP}/llama.cpp/convert_hf_to_gguf.py {built} --outtype {kind} --outfile {folder}/s4-{kind}.gguf 2>&1 | tail -1", f"convert {kind}")


together(lambda: convert("f16", WORK / "gguf"), lambda: convert("f32", WORK / "gguf"), lambda: convert("bf16", TMP))
RESULTS["determinism"]["same F32 GGUF as the laptop"] = sha256(WORK / "gguf/s4-f32.gguf") == LAPTOP_F32_GGUF
RESULTS["determinism"]["same BF16 GGUF as the laptop"] = sha256(TMP / "s4-bf16.gguf") == LAPTOP_BF16_GGUF
save_results()
print(json.dumps(RESULTS, indent=2))
