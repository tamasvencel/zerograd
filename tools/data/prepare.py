"""Downloads the practice and test questions, and prepares them for zerograd.

    tools/.venv/Scripts/python tools/data/prepare.py

Needs huggingface_hub and pyarrow==27.0.0 in tools/.venv.

Writes, under data/ (git ignores everything there except manifest.json):
    practice/pool.jsonl     questions the weight author may practise on
    practice/check.jsonl    400 practice questions set aside for the early-stop check
    sealed/<test>.jsonl     the test questions; nobody looks at them before the final test
    <name>.key.jsonl        the right answers, next to each of these files
    manifest.json           where everything came from, with counts and fingerprints

It only prints counts, never a question. Running it again gives the same files.
"""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent.parent / "data"
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
MATH = ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3")
MATH500 = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
IFEVAL = ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84")
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]

# Qwen's recommended line for maths questions.
MATHS_LINE = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SEQUENCE = 8  # words
CHECK = 200  # questions per practice source


def words(text: str) -> list[str]:
    """Lower case, without punctuation and extra spaces."""
    return re.sub(r"[\W_]+", " ", text.lower()).split()


def sequences(text: str) -> set[tuple]:
    w = words(text)
    return {tuple(w[i : i + SEQUENCE]) for i in range(len(w) - SEQUENCE + 1)}


def near_copies(practice: dict[str, str], test: dict[str, str]) -> set[str]:
    """The practice questions that are too close to a test question: the same
    words, or half of the 8-word sequences of either one found in the other."""
    same = {tuple(words(t)) for t in test.values()}
    sizes, where = {}, defaultdict(list)
    for id, text in test.items():
        found = sequences(text)
        sizes[id] = len(found)
        for s in found:
            where[s].append(id)
    removed = set()
    for id, text in practice.items():
        mine = sequences(text)
        shared = Counter(t for s in mine for t in where.get(s, ()))
        if tuple(words(text)) in same or any(2 * n >= min(len(mine), sizes[t]) for t, n in shared.items()):
            removed.add(id)
    return removed


def boxed(solution: str) -> str:
    r"""The content of the last \boxed{...} (or \fbox{...}, or \boxed 7)."""
    start = max(solution.rfind("\\boxed"), solution.rfind("\\fbox"))
    if start < 0:
        raise ValueError("no boxed answer")
    rest = solution[start:].split("boxed" if solution.startswith("\\boxed", start) else "fbox", 1)[1]
    if not rest.startswith("{"):
        return re.match(r"\s*([^\s$.]+)", rest)[1]
    depth, i = 0, 0
    while i < len(rest):
        if rest[i] == "\\":
            i += 2  # an escaped character, such as \}
            continue
        depth += {"{": 1, "}": -1}.get(rest[i], 0)
        if depth == 0:
            return rest[1:i]
        i += 1
    raise ValueError("the boxed answer has no end")


def final_number(solution: str) -> str:
    """What follows #### in a GSM8K solution."""
    if "####" not in solution:
        raise ValueError("no final answer")
    return solution.rsplit("####", 1)[1].strip().replace(",", "")


def split(ids: list[str], count: int) -> tuple[list[str], list[str]]:
    """`count` ids drawn at random (always the same ones), and the rest."""
    ids = sorted(ids)
    drawn = set(random.Random(1).sample(ids, count))
    return [i for i in ids if i in drawn], [i for i in ids if i not in drawn]


def rows(source: tuple[str, str], file: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    dataset, revision = source
    # Inside sealed/, because some of these files hold test questions.
    folder = DATA / "sealed" / "download" / dataset.replace("/", "--")
    path = hf_hub_download(dataset, file, repo_type="dataset", revision=revision, local_dir=folder)
    if file.endswith(".parquet"):
        import pyarrow.parquet

        return pyarrow.parquet.read_table(path).to_pylist()
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write(name: str, lines: list[dict], files: dict) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")
    path.write_bytes(raw)
    files[name] = {
        "count": len(lines),
        "fingerprint": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "sealed": name.startswith("sealed/"),
    }
    print(f"{len(lines):6} {name}")


def main() -> None:
    def gsm8k(part: str) -> dict:
        table = rows(GSM8K, f"main/{part}-00000-of-00001.parquet")
        return {f"gsm8k-{part}-{i}": (r["question"], final_number(r["answer"])) for i, r in enumerate(table)}

    tests = {
        "math500": {f"math500-{i}": (r["problem"], r["answer"]) for i, r in enumerate(rows(MATH500, "test.jsonl"))},
        "gsm8k": gsm8k("test"),
    }
    math = {}
    for subject in SUBJECTS:
        for i, r in enumerate(rows(MATH, f"{subject}/train-00000-of-00001.parquet")):
            math[f"math-train-{subject}-{i}"] = (r["problem"], boxed(r["solution"]))
    practice = {"gsm8k": gsm8k("train"), "math": math}
    ifeval = rows(IFEVAL, "ifeval_input_data.jsonl")

    test_texts = {id: q for test in tests.values() for id, (q, _) in test.items()}
    test_texts |= {f"ifeval-{r['key']}": r["prompt"] for r in ifeval}

    files: dict = {}
    counts = {name: len(p) for name, p in practice.items()}
    removed, check, pool, answers = {}, [], [], {}
    for name, questions in practice.items():
        copies = near_copies({id: q for id, (q, _) in questions.items()}, test_texts)
        removed[name] = len(copies)
        a, b = split([id for id in questions if id not in copies], CHECK)
        check, pool = check + a, pool + b
        answers |= questions

    def save(name: str, ids: list[str], source: dict) -> None:
        write(f"{name}.jsonl", [{"id": id, "question": source[id][0] + MATHS_LINE} for id in ids], files)
        write(f"{name}.key.jsonl", [{"id": id, "kind": "math", "answer": source[id][1]} for id in ids], files)

    save("practice/pool", pool, answers)
    save("practice/check", check, answers)
    for name, test in tests.items():
        save(f"sealed/{name}", list(test), test)
    write("sealed/ifeval.jsonl", [{"id": f"ifeval-{r['key']}", "question": r["prompt"]} for r in ifeval], files)
    keys = ["prompt", "instruction_id_list", "kwargs"]
    write("sealed/ifeval.key.jsonl", [{"id": f"ifeval-{r['key']}", "kind": "ifeval"} | {k: r[k] for k in keys} for r in ifeval], files)

    for name in practice:
        print(f"{name}: {counts[name]} practice questions, {removed[name]} removed as too close to a test question, {counts[name] - removed[name]} left")
    sources = {
        "gsm8k": GSM8K, "math": MATH, "math500": MATH500, "ifeval": IFEVAL,
    }
    manifest = {
        "sources": {name: {"dataset": d, "revision": r} for name, (d, r) in sources.items()},
        "practice_questions": counts,
        "removed": removed,
        "files": files,
    }
    (DATA / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
