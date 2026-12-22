# Done on 2026-12-21; kept as the record behind spikes/s2-kaggle/RESULT.md. To run it
# again, build-rust must be the version of that day, which also built `compare`.
#
# Runs on 2 x T4. Uses the programs and GGUFs of the two build jobs, and the
# reference numbers for the edited model (reference/s4, from zerograd-reference).
#   GPU 0: speed at 1-32 parallel answers, then the stop test, then the comparison
#   GPU 1: speed deep into long answers, and the largest context that fits
# Output: results.json and one text file per run.
import signal

# Kaggle's input folders are read-only and lose the "executable" flag, so copy the programs.
BIN = TMP / "bin"
for name in ("llama-server", "compare"):
    shutil.copytree(find_input(name).parent, BIN, dirs_exist_ok=True)
for f in BIN.iterdir():
    f.chmod(0o755)
F16, F32 = find_input("s4-f16.gguf"), find_input("s4-f32.gguf")
REF = find_input("ref.safetensors").parent
assert json.loads((REF / "ref.json").read_text(encoding="utf-8"))["model"] == "/tmp/zerograd-model", "expected the edited model's reference"


def env(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "LD_LIBRARY_PATH": f"{BIN}:/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")}


# ---- GPU memory, once a second ----
memory, stop_sampling = [], threading.Event()


def sample():
    while not stop_sampling.wait(1):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        memory.append((time.time(), [int(x) for x in out.split()]))


def run(name, gpu, args):
    """Runs a program, saves its output, and records its time, exit code and peak GPU memory."""
    t0 = time.time()
    r = subprocess.run([str(a) for a in args], env=env(gpu), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    t1 = time.time()
    (WORK / f"{name}.txt").write_text(r.stdout)
    peak = max((m[gpu] for t, m in memory if t0 <= t <= t1), default=None)
    RESULTS.setdefault("runs", {})[name] = {"seconds": round(t1 - t0, 1), "exit": r.returncode, "peak_vram_mib": peak}
    save_results()
    shown = [l for l in r.stdout.splitlines() if l.startswith("|") or "offloaded" in l or "summary" in l or l.startswith("  ")]
    print(f"== {name}: {RESULTS['runs'][name]}\n" + "\n".join(shown[-45:] if r.returncode == 0 else r.stdout.splitlines()[-25:]), flush=True)
    return r


def bench(name, gpu, model, prompt, answer, parallel, ctx):
    return run(name, gpu, [BIN / "llama-batched-bench", "-m", model, "-ngl", 99, "-t", 1, "-b", 2048, "-ub", 512,
                           "-c", ctx, "-npp", prompt, "-ntg", answer, "-npl", parallel])


def get(url):
    return json.loads(urllib.request.urlopen(url, timeout=5).read())


def stop_test():
    """Does cutting a streamed request free its slot in llama-server?"""
    url = "http://127.0.0.1:8080"
    with open(WORK / "server.txt", "w") as out:
        server = subprocess.Popen([str(a) for a in (BIN / "llama-server", "-m", F16, "-ngl", 99, "--jinja", "--slots", "-np", 8, "-c", 8 * 32768, "--port", 8080)],
                                  env=env(0), stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if get(url + "/health")["status"] == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        body = {"messages": [{"role": "user", "content": "Prove that there are infinitely many primes, then check every step twice."}],
                "chat_template_kwargs": {"enable_thinking": True}, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                "presence_penalty": 1.5, "max_tokens": 32000, "ignore_eos": True, "stream": True}
        busy = lambda: sum(s["is_processing"] for s in get(url + "/slots"))
        with open(TMP / "stream.txt", "w") as stream:
            curl = subprocess.Popen(["curl", "-sN", url + "/v1/chat/completions", "-H", "Content-Type: application/json", "-d", json.dumps(body)], stdout=stream)
            time.sleep(10)
            before, alive = busy(), curl.poll() is None
            curl.send_signal(signal.SIGKILL)
            t0, freed = time.time(), None
            while time.time() - t0 < 30:
                if busy() == 0:
                    freed = round(time.time() - t0, 2)
                    break
                time.sleep(0.1)
        text = (TMP / "stream.txt").read_text(errors="replace")
        RESULTS["stop test"] = {"busy slots before the cut": before, "request still running before the cut": alive,
                                "chunks received": text.count("data: "), "thinking was streamed": "reasoning_content" in text,
                                "seconds until the slot was free": freed}
        print("== stop test:", RESULTS["stop test"], flush=True)
    finally:
        server.terminate()
        server.wait(30)
        save_results()


def gpu0():
    bench("speed-f16", 0, F16, 512, 1024, "1,8,16,32", 32 * 1536)
    bench("speed-f32", 0, F32, 512, 512, "1,8,32", 32 * 1024)
    stop_test()
    for kind, model in (("f16", F16), ("f32", F32)):
        run(f"compare-s4-{kind}-cuda", 0, [BIN / "compare", model, REF])


def gpu1():
    # Speed for 512 more tokens when each of 8 answers already holds this many.
    bench("depth-f16-x8", 1, F16, "512,8192,16384,32256", 512, 8, 8 * 32768)
    bench("depth-f16-x16", 1, F16, "8192,32256", 512, 16, 16 * 32768)
    # Do 32 answers of 32,768 tokens fit in memory? Short run: the memory is reserved up front.
    bench("fit-f16-x32", 1, F16, 512, 32, 32, 32 * 32768)


threading.Thread(target=sample, daemon=True).start()
t0 = time.time()
together(gpu0, gpu1)
stop_sampling.set()
RESULTS["seconds"]["all"] = round(time.time() - t0, 1)
save_results()
