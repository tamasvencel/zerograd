# Runs one zerograd job on 2 x T4: `zerograd job make` prepares it (see
# crates/zerograd/src/job.rs), and job.py puts it into JOB as a packed archive.
# BIG lists the files that come as a dataset instead, with their fingerprints.
# Output: run/ (the finished run folder) and results.json.
import json, re, sys, tarfile


def check_source(spec, results):
    """Stops if the programs were built from other source code than the laptop's."""
    if results.get("source") != spec["source"]:
        sys.exit(
            f"the programs on Kaggle were built from source {results.get('source')}, but this job needs {spec['source']}.\n"
            "Build them again: python kaggle/job.py push build-rust"
        )


def main():
    root, bin_dir, run_dir = TMP / "project", TMP / "bin", WORK / "run"
    job = root / "job"
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(JOB))) as tar:
        tar.extractall(job, filter="data")
    spec = json.loads((job / "spec.json").read_text(encoding="utf-8"))
    big = BIG | spec["big"]
    if big:
        take_big({"big": big}, find_input("inputs.bin"), job)
    RESULTS["job"] = job_id(job)
    save_results()
    rust = find_input("zerograd").parent
    check_source(spec, json.loads((rust.parent / "results.json").read_text()))

    # The run folder is the output folder, so answers are safe as soon as they are written.
    run_dir.mkdir()
    for name in ("run.json", "answers.jsonl"):
        if (job / name).exists():
            shutil.copy(job / name, run_dir)
    (root / "runs").mkdir()
    (root / "runs" / spec["run_id"]).symlink_to(run_dir)
    (root / "models").mkdir()
    shutil.copy(job / "base.json", root / "models/base.json")
    if spec["releases"]:
        shutil.copytree(job / "releases", root / "releases")

    # Kaggle's input folders are read-only and lose the "executable" flag, so copy the programs.
    llama = find_input("llama-server").parent
    if (llama.parent / "results.json").exists():  # says nothing for builds from before 2026-12-24
        built = json.loads((llama.parent / "results.json").read_text()).get("llama", LLAMA_COMMIT)
        assert built == LLAMA_COMMIT, f"llama-server was built from {built}: python kaggle/job.py push build-llama"
    for folder in (rust, llama):
        shutil.copytree(folder, bin_dir, dirs_exist_ok=True)
    for f in bin_dir.iterdir():
        f.chmod(0o755)

    def model():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=root / "models/base")

    t0 = time.time()
    together(llama_source, model)
    (root / "third_party").mkdir()
    (TMP / "llama.cpp").rename(root / "third_party/llama.cpp")
    sh(f"{sys.executable} -m pip install -q {CONVERTER_NEEDS} {root}/third_party/llama.cpp/gguf-py")
    RESULTS["seconds"]["download"] = round(time.time() - t0, 1)

    os.environ["ZEROGRAD_PYTHON"] = sys.executable
    os.environ["ZEROGRAD_LLAMA_SERVER"] = str(bin_dir / "llama-server")
    os.environ["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")
    zerograd = bin_dir / "zerograd"
    model_id = spec["command"][1]
    sh(f"{zerograd} base verify", "check the base", cwd=root)
    if spec["releases"]:
        sh(f"{zerograd} build {model_id}", "build the release", cwd=root)
    kind = json.loads((run_dir / "run.json").read_text())["format"]
    sh(f"{zerograd} gguf {model_id} --format {kind}", "make the GGUF", cwd=root)

    env = dict(os.environ)
    if spec["command"][0] == "record":
        env["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU is enough for reading
    print("$ zerograd", *spec["command"], flush=True)
    t0, report = time.time(), []
    p = subprocess.Popen([str(zerograd), *spec["command"]], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
        if not re.match(r"(read )?\d+ of \d+ (answers|texts)$", line):
            report.append(line)
    # A failed command doesn't fail the job: what it did finish should still be fetched.
    RESULTS["exit"] = p.wait()
    RESULTS["report"] = "".join(report[-60:])
    RESULTS["seconds"]["run"] = round(time.time() - t0, 1)
    save_results()


if __name__ == "__main__":
    main()
