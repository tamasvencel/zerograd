"""Gets llama-server for the laptop: llama.cpp's official Windows build b12388,
the same version zerograd is pinned to. Unpacks it into third_party/llama-server/.

    python tools/get_llama_server.py
"""
import hashlib, pathlib, shutil, urllib.request, zipfile

NAME = "llama-b12388-bin-win-cpu-x64.zip"
URL = f"https://github.com/ggml-org/llama.cpp/releases/download/b12388/{NAME}"
SHA256 = "727a0ca50a3220be05c2d3bb667c84c83dcab768c1592992636d7940d565db16"

third_party = pathlib.Path(__file__).resolve().parent.parent / "third_party"
archive, target = third_party / "download" / NAME, third_party / "llama-server"
if not archive.exists():
    print("downloading", URL)
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".partial")
    with urllib.request.urlopen(URL, timeout=60) as r, open(partial, "wb") as f:
        shutil.copyfileobj(r, f)
    partial.replace(archive)
found = hashlib.sha256(archive.read_bytes()).hexdigest()
if found != SHA256:
    raise SystemExit(f"{archive} has fingerprint {found}, expected {SHA256}. Delete it and try again.")
with zipfile.ZipFile(archive) as z:
    z.extractall(target)
print("ok:", target / "llama-server.exe")
