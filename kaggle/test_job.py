"""Tests for how job.py packs a job. Nothing is sent anywhere.

    tools/.venv/Scripts/python kaggle/test_job.py
"""

import base64
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import job
import jobfiles


class Packing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "job"

    def write(self, files: dict[str, int], big=()):
        """A job folder with files of these sizes that can't be compressed."""
        for name, size in files.items():
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(os.urandom(size))
        spec = {"big": {name: fingerprint(self.folder / name) for name in big}}
        (self.folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

    def arrive(self, change=lambda big: big) -> Path:
        """Unpacks the job as kaggle/run/run.py does."""
        there = Path(self.tmp.name) / "there"
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(job.job_archive(self.folder)))) as tar:
            tar.extractall(there, filter="data")
        spec = json.loads((there / "spec.json").read_text(encoding="utf-8"))
        big = change(job.big_fingerprints(self.folder)) | spec["big"]
        if big:
            archive = Path(self.tmp.name) / "inputs.bin"
            archive.write_bytes(job.big_archive(self.folder))
            jobfiles.take_big({"big": big}, archive, there)
        return there

    def contents(self, folder: Path) -> dict[str, bytes]:
        return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    def test_large_patch_goes_into_the_dataset(self):
        self.write({"problems.jsonl": 1000, "releases/a/patch.safetensors": 900, "releases/b/patch.safetensors": 2_000_000, "releases/b/release.json": 500})
        self.assertEqual(job.big_files(self.folder), ["releases/b/patch.safetensors"])
        self.assertLess(len(job.job_archive(self.folder)), job.MAX_SCRIPT)
        self.assertEqual(self.contents(self.arrive()), self.contents(self.folder))

    def test_small_job_needs_no_dataset(self):
        self.write({"problems.jsonl": 1000, "releases/a/patch.safetensors": 50_000})
        self.assertEqual(job.big_files(self.folder), [])
        self.assertEqual(self.contents(self.arrive()), self.contents(self.folder))

    def test_listed_files_and_patches_together(self):
        self.write({"answers.jsonl": 3_000_000, "releases/a/patch.safetensors": 800_000}, big=["answers.jsonl"])
        self.assertEqual(job.big_files(self.folder), ["answers.jsonl", "releases/a/patch.safetensors"])
        self.assertEqual(self.contents(self.arrive()), self.contents(self.folder))

    def test_another_patch_is_refused(self):
        self.write({"releases/a/patch.safetensors": 800_000})
        with self.assertRaises(SystemExit) as stop:
            self.arrive(lambda big: {name: "sha256:00" for name in big})
        self.assertIn("releases/a/patch.safetensors", str(stop.exception))


def fingerprint(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
