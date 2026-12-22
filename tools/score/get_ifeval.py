"""Gets Google's IFEval checker, unchanged, into third_party/ifeval/.

    python tools/score/get_ifeval.py

Also gets the sentence splitter's data (NLTK's punkt_tab), which one check needs.
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

GOOGLE = "https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/"
PUNKT = "https://raw.githubusercontent.com/nltk/nltk_data/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip"
FILES = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_test.py": "e677c190c393162f7733e89ca3b47ae98b6d9e816d800681d6e14ad918128de5",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
TARGET = Path(__file__).resolve().parents[2] / "third_party/ifeval"


def get(url: str, expected: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        raise SystemExit(f"{url} has fingerprint {found}, expected {expected}")
    return data


def main() -> None:
    package = TARGET / "instruction_following_eval"
    package.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        (package / name).write_bytes(get(GOOGLE + name, expected))
    with zipfile.ZipFile(io.BytesIO(get(PUNKT, PUNKT_SHA256))) as z:
        z.extractall(TARGET / "nltk_data/tokenizers")
    print("ok:", TARGET)


if __name__ == "__main__":
    main()
