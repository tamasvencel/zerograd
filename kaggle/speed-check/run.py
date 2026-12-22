# Runs on 2 x T4. How fast does llama-server generate with our settings, and what
# slows it down? Compares picking the next token on the processor with picking it
# on the GPU ("backend sampling", experimental in llama.cpp), and checks that both
# pick the same tokens. Uses everyday questions of our own.
# Output: results.json with counts and speeds only.
import signal

BIN = TMP / "bin"
CONTEXT = 32768 + 1024  # tokens per answer, question included
QUESTIONS = [
    "A shop sells pens in packs of 6. How many packs do I need for 45 pens?",
    "Explain how a refrigerator keeps food cold.",
    "Write a long story about a lighthouse keeper who finds a map.",
    "Compare trains and planes for a trip of 600 kilometres.",
    "How do I plan a vegetable garden for a small balcony?",
    "Prove that the sum of two odd numbers is even, then check every step.",
    "What should I look at before buying a used bicycle?",
    "Describe how bread is made, from the field to the table.",
]


def body(prompt, seed, tokens, **more):
    return {"prompt": prompt, "seed": seed, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
            "n_predict": tokens, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 262144,
            "samplers": ["penalties", "temperature", "top_k", "top_p"], "cache_prompt": False,
            "return_tokens": True, "stream": True, **more}


class Server:
    def __init__(self, gpu, port, parallel):
        self.url = f"http://127.0.0.1:{port}"
        self.log = open(TMP / f"server-{port}.txt", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "LD_LIBRARY_PATH": f"{BIN}:/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")}
        # The same options as crates/zerograd/src/server.rs.
        args = [BIN / "llama-server", "-m", TMP / "base-f32.gguf", "--host", "127.0.0.1", "--port", port, "-np", parallel, "-c", parallel * CONTEXT,
                "--no-kv-unified", "--no-context-shift", "-fit", "off", "--cache-ram", "0", "--no-ui", "--offline", "-ngl", "99"]
        self.process = subprocess.Popen([str(a) for a in args], env=env, stdout=self.log, stderr=subprocess.STDOUT)

    def ready(self):
        for _ in range(600):
            if self.process.poll() is not None:
                raise RuntimeError("the server stopped:\n" + pathlib.Path(self.log.name).read_text()[-1500:])
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("the server didn't start")

    def post(self, path, data):
        request = urllib.request.Request(self.url + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(request, timeout=600).read())

    def prompt(self, question):
        return self.post("/apply-template", {"messages": [{"role": "user", "content": question}], "chat_template_kwargs": {"enable_thinking": True}})["prompt"]

    def answer(self, data):
        """One streamed answer, received by curl: its tokens, and when each piece came."""
        curl = subprocess.Popen(["curl", "-sN", self.url + "/completion", "-H", "Content-Type: application/json", "-d", "@-"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        curl.stdin.write(json.dumps(data).encode())
        curl.stdin.close()
        lines = [(time.time(), l) for l in curl.stdout if l.startswith(b"data: ")]
        curl.wait()
        chunks = [json.loads(l[6:]) for _, l in lines]
        if not chunks or "timings" not in chunks[-1]:
            raise RuntimeError("no complete answer")
        return [t for c in chunks for t in c.get("tokens", [])], chunks[-1]["timings"], [when for when, _ in lines]

    def stop(self):
        self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)


def attempt(name, f):
    """One failed setting must not lose the others' results."""
    t0 = time.time()
    try:
        RESULTS[name] = f()
    except Exception as e:
        RESULTS[name] = {"error": str(e)[-1500:]}
    RESULTS["seconds"][name] = round(time.time() - t0, 1)
    print(f"== {name}: {RESULTS[name]}", flush=True)
    save_results()


def speed(servers_per_gpu, parallel, tokens, filler=0, **more):
    """Both GPUs at full load, as in a real job."""
    servers = [Server(gpu, 8100 + 10 * gpu + i, parallel) for gpu in (0, 1) for i in range(servers_per_gpu)]
    try:
        for s in servers:
            s.ready()
        memory = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        text = "".join(f"Note {i}: box {i * 7919 % 1000} holds {i * 31 % 97} items.\n" for i in range(filler))
        work = [(s, body(s.prompt(text + QUESTIONS[i % len(QUESTIONS)]), i, tokens, **more)) for s in servers for i in range(parallel)]
        with ThreadPoolExecutor(len(work)) as pool:
            done = list(pool.map(lambda w: w[0].answer(w[1]), work))
        # Only the time in which every answer was being written, so that reading the questions doesn't count.
        start, end = max(times[0] for *_, times in done), min(times[-1] for *_, times in done)
        pieces = sum(start < when <= end for *_, times in done for when in times)
        return {"tokens per second, both GPUs": round(pieces / (end - start)) if end - start > 5 else None, "measured seconds": round(end - start, 1),
                "question tokens": done[0][1]["prompt_n"], "answer tokens": sum(d[1]["predicted_n"] for d in done), "GPU memory MiB": memory}
    finally:
        for s in servers:
            s.stop()


def same_tokens():
    """The same seeds, one answer at a time: GPU 0 picks on the processor, GPU 1 on the GPU."""
    servers = [Server(gpu, 8100 + gpu, 1) for gpu in (0, 1)]
    try:
        for s in servers:
            s.ready()

        def answers(s, **more):
            return [s.answer(body(s.prompt(q), 1000 + i, 500, **more))[0] for i, q in enumerate(QUESTIONS)]

        with ThreadPoolExecutor(2) as pool:
            on_cpu = pool.submit(answers, servers[0])
            on_gpu = pool.submit(answers, servers[1], backend_sampling=True, repeat_last_n=CONTEXT)
            a, b = on_cpu.result(), on_gpu.result()
        first = [next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), None) for p, q in zip(a, b)]
        return {"answers": len(a), "tokens": [len(p) for p in a], "first different token (None: all the same)": first}
    finally:
        for s in servers:
            s.stop()


def model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=TMP / "base")


shutil.copytree(find_input("llama-server").parent, BIN)
for f in BIN.iterdir():
    f.chmod(0o755)
together(llama_source, model)
sh(f"{sys.executable} -m pip install -q {CONVERTER_NEEDS} {TMP}/llama.cpp/gguf-py")
sh(f"{sys.executable} {TMP}/llama.cpp/convert_hf_to_gguf.py {TMP}/base --outtype f32 --outfile {TMP}/base-f32.gguf > /tmp/convert.log 2>&1", "make the GGUF")
RESULTS["processors"] = os.cpu_count()

# The window must hold a whole answer with its question. A larger one only costs time.
gpu = {"backend_sampling": True, "repeat_last_n": CONTEXT}
attempt("same tokens", same_tokens)
attempt("16 answers, picked on the processor", lambda: speed(1, 16, 300))
attempt("24 answers", lambda: speed(1, 24, 600, **gpu))
attempt("two servers of 10", lambda: speed(2, 10, 600, **gpu))
# Halfway through a full-length answer: about the average speed of the whole answer.
attempt("24 answers, long texts", lambda: speed(1, 24, 1200, filler=930, **gpu))
attempt("two servers of 10, long texts", lambda: speed(2, 10, 1200, filler=930, **gpu))
