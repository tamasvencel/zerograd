# What the jobs of `zerograd job make` share. job.py puts it in front of
# run/run.py and train/run.py, after common.py.
import hashlib, json, sys, tarfile


def take_big(spec, archive, job):
    """Unpacks the files that came as a dataset. Stops if they aren't exactly this
    job's: the dataset is overwritten when another job with large files is sent."""
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        for name, expected in spec["big"].items():
            if name not in names:
                sys.exit(f"{name} is not in the dataset: it belongs to another job")
            tar.extract(name, job, filter="data")
            with open(job / name, "rb") as f:
                found = "sha256:" + hashlib.file_digest(f, "sha256").hexdigest()
            if found != expected:
                sys.exit(f"{name} in the dataset is not this job's: found {found}, expected {expected}")


def job_id(job):
    """Says which job this is: the same as `job_id` in crates/zerograd/src/job.rs."""
    data = b""
    for name in ("spec.json", "answers.jsonl"):
        file = job / name
        found = hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else "none"
        data += f"{name} {found}\n".encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()
