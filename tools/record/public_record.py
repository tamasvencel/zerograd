"""Makes the versions of the author's log and question files that can be published.

    python tools/record/public_record.py           writes both files
    python tools/record/public_record.py --check   says whether they are up to date

The full log (logs/exposure.jsonl) and most question files (edits/*.jsonl) quote
questions of GSM8K and MATH, so they aren't in git. In git instead:

  logs/commands.jsonl    every entry of the log without the text that was shown, only its
                         length. `line` is the SHA-256 of the full entry and `prev` that of
                         the entry before, so a full log can be checked against this file.
  edits/questions.json   the ids of the practice questions in each file, and the
                         fingerprint of every file that isn't in git.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = {"damage.jsonl"}  # written by the author, no dataset questions


def fingerprint(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def public_log(text: str) -> str:
    """The log without outputs. Refuses a log whose chain is broken."""
    rows, last = [], None
    for number, line in enumerate(text.rstrip("\n").split("\n"), 1):
        entry = json.loads(line)
        if entry["seq"] != number or entry["prev"] != last:
            raise SystemExit(f"entry {number} doesn't follow from the one before it: the log was changed")
        last = fingerprint(line.encode())
        entry["output_characters"] = len(entry.pop("output"))
        entry["line"] = last
        rows.append(json.dumps(entry, ensure_ascii=False))
    return "\n".join(rows) + "\n"


def question_sets(folder: Path) -> str:
    """Ids and fingerprints of the files in `folder` that stay out of git."""
    sets, texts = {}, {}
    for path in sorted(folder.glob("*.jsonl")):
        if path.name in PUBLIC:
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
        mark = fingerprint(path.read_bytes())
        if all("question" in row for row in rows):
            sets[path.name] = {"count": len(rows), "fingerprint": mark, "ids": [row["id"] for row in rows]}
        else:
            texts[path.name] = {"count": len(rows), "fingerprint": mark}
    result = {
        "about": "Practice questions the author used, by id. tools/data/prepare.py gives these ids to the questions of the training sets named in data/manifest.json.",
        "question_files": sets,
        "text_files": texts,
    }
    return json.dumps(result, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    log = ROOT / "logs/exposure.jsonl"
    if not log.exists():
        raise SystemExit("logs/exposure.jsonl isn't here: only the owner's copy has the full log")
    # split only at \n, as the program does
    wanted = {
        ROOT / "logs/commands.jsonl": public_log(log.read_bytes().decode("utf-8")),
        ROOT / "edits/questions.json": question_sets(ROOT / "edits"),
    }
    old = []
    for path, text in wanted.items():
        if args.check:
            if not path.exists() or path.read_bytes() != text.encode():
                old.append(path.name)
        else:
            path.write_bytes(text.encode())
            print(f"wrote {path.relative_to(ROOT).as_posix()}")
    if old:
        sys.exit("not up to date: " + ", ".join(old))


if __name__ == "__main__":
    main()
