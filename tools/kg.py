"""Run the Kaggle command-line tool with the token from the project's .env file.

Usage (from the repository root):
    tools/.venv/Scripts/python tools/kg.py <kaggle arguments>
    e.g. tools/.venv/Scripts/python tools/kg.py kernels list --mine

The .env file (git ignores it) holds one line:
    KAGGLE_API_TOKEN=<your token>

The Kaggle tool reads KAGGLE_API_TOKEN from the environment but never reads
.env files itself, so this script loads the file first and then hands over.
"""

import os
import sys
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path) -> None:
    """Put each KEY=VALUE line of the file into the environment.

    Blank lines and lines starting with # are skipped. Surrounding quotes
    around the value are removed. A variable already set is left alone.
    """
    if not path.is_file():
        sys.exit(f"{path} not found: create it with the line KAGGLE_API_TOKEN=<your token>")
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            sys.exit(f"{path}:{number}: expected KEY=VALUE")
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def main() -> None:
    load_env(ENV_FILE)
    if not os.environ.get("KAGGLE_API_TOKEN"):
        sys.exit(f"{ENV_FILE} has no KAGGLE_API_TOKEN line")
    from kaggle.cli import main as kaggle_main  # imported after the token is set

    sys.argv = ["kaggle", *sys.argv[1:]]
    kaggle_main()


if __name__ == "__main__":
    main()
