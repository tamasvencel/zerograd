"""Checks every tool call of an authoring session, before it happens.

Claude Code calls this with the tool call as JSON on stdin (a PreToolUse hook).
Exit code 2 blocks the call. Allowed: one plain `zerograd` command, and the file
tools inside edits/. Anything else is blocked, also if this script itself fails.

The permission rules in settings.json say the same, but Claude Code lets some
read-only commands (cat, git show...) through without a rule.
"""

import json
import os
import re
import sys
from pathlib import Path

# zerograd and its arguments, on one line. Nothing the shell would act on: no
# ; & | < > $ ` \ and no quotes inside quotes.
WORD = r"""(?:[\w./:,=@+-]+|"[\w ./:,=@+()?'-]*"|'[\w ./:,=@+()?-]*')"""
COMMAND = re.compile(rf"zerograd(?: +{WORD})*(?: 2>&1)?", re.ASCII)
FILE_TOOLS = {"Read", "Edit", "Write", "Glob", "Grep"}


def inside(path: str, edits: Path) -> bool:
    if os.name == "nt":
        path = re.sub(r"^/([a-zA-Z])/", r"\1:/", path)  # Git Bash style
    return (edits / path).resolve().is_relative_to(edits.resolve())


def problem(call: dict, edits: Path) -> str | None:
    """Why the call isn't allowed, or None if it is."""
    tool, args = call["tool_name"], call["tool_input"]
    if tool == "Bash":
        if COMMAND.fullmatch(args["command"].strip(" ")):
            return None
        return "only a single, plain zerograd command is allowed here"
    if tool in FILE_TOOLS:
        paths = [args[k] for k in ("file_path", "path") if args.get(k)]
        if tool == "Glob":
            paths.append(args["pattern"])
        if tool == "Grep" and args.get("glob"):
            paths.append(args["glob"])
        if tool in ("Read", "Edit", "Write") and not args.get("file_path"):
            return "no file given"
        # The start of a pattern decides where it looks; ".." could come later too.
        if all(inside(re.split(r"[*?\[{]", p)[0], edits) and ".." not in p for p in paths):
            return None
        return "only files in edits/ are allowed here"
    return f"the tool {tool} is not allowed here"


def main() -> int:
    try:
        why = problem(json.load(sys.stdin), Path(os.environ["ZEROGRAD_ROOT"]) / "edits")
    except Exception as e:
        why = f"the guard failed: {e!r}"
    if why:
        print(why, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
