"""Gets llama-server for the laptop: llama.cpp's official Windows build b12388,
the same version zerograd is pinned to.

    python tools/get_llama_server.py          for the processor, into third_party/llama-server/
    python tools/get_llama_server.py --gpu    for an NVIDIA GPU, into third_party/llama-server-cuda/ (600 MB)

author/start.py uses the GPU version if it is there. Elsewhere, set ZEROGRAD_LLAMA_SERVER to its llama-server.exe.
"""
import hashlib, pathlib, shutil, sys, urllib.request, zipfile

URL = "https://github.com/ggml-org/llama.cpp/releases/download/b12388/"
CPU = {"llama-b12388-bin-win-cpu-x64.zip": "727a0ca50a3220be05c2d3bb667c84c83dcab768c1592992636d7940d565db16"}
GPU = {
    "llama-b12388-bin-win-cuda-13.5-x64.zip": "24bd9cf8264535575651101156c7030856397f438f970ba4518a8eafccbc296a",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}

if sys.argv[1:] not in ([], ["--gpu"]):
    raise SystemExit(__doc__)
gpu = bool(sys.argv[1:])
third_party = pathlib.Path(__file__).resolve().parent.parent / "third_party"
target = third_party / ("llama-server-cuda" if gpu else "llama-server")
for name, sha256 in (GPU if gpu else CPU).items():
    archive = third_party / "download" / name
    if not archive.exists():
        print("downloading", URL + name)
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".partial")
        with urllib.request.urlopen(URL + name, timeout=60) as r, open(partial, "wb") as f:
            shutil.copyfileobj(r, f)
        partial.replace(archive)
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    if found != sha256:
        raise SystemExit(f"{archive} has fingerprint {found}, expected {sha256}. Delete it and try again.")
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
print("ok:", target / "llama-server.exe")
