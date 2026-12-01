"""Durable local records for interrupted or concurrent paired benchmark runs."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


def read_json(path):
    """Read a small UTF-8 experiment record."""
    return json.loads(path.read_text(encoding="utf-8"))


def sync_directory(path):
    """Persist directory entries as well as file contents after renaming a billing receipt."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_directory(path):
    """Publish new run directories before marking any outbound turn in flight."""
    if not path.is_dir():
        durable_directory(path.parent)
        path.mkdir(exist_ok=True)
        sync_directory(path.parent)


def atomic_write(path, text):
    """Publish a complete receipt on the same filesystem under the caller's lock."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    sync_directory(path.parent)


def save(path, value):
    """Replace a single JSON record atomically."""
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


@contextmanager
def run_lock(folder):
    """Prevent two local processes from placing provider calls for the same run."""
    durable_directory(folder)
    with (folder / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is using {folder}") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def verify_run(folder, filename, expected, resume):
    """Require the original experiment identity before resuming its requests."""
    path = folder / filename
    if path.exists():
        if not resume:
            raise FileExistsError(
                f"Run exists in {folder}; select --resume to continue"
            )
        if read_json(path) != expected:
            raise ValueError(f"Existing {filename} describes different inputs")
        return
    if any(p.name not in {".run.lock", filename + ".tmp"} for p in folder.iterdir()):
        raise ValueError(f"Missing {filename} in a nonempty run directory: {folder}")
    save(path, expected)


def checkpoint_hashes(checkpoint):
    """Fingerprint model configuration, temperatures, heads and adapter files."""
    if not checkpoint:
        return {}
    paths = sorted(p for p in checkpoint.rglob("*") if p.is_file())
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[str(path.relative_to(checkpoint))] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return result


def protocol_hashes():
    """Identify the runner and policy source used by the experiment."""
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__).with_name("run_pairs.py"), Path(__file__).resolve()]
    for package in ("tcin_model", "tcin_harness"):
        paths.extend(sorted((root / "src" / package).glob("*.py")))
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def digest(value):
    """Hash a canonical JSON representation for a reproducible case identifier."""
    wire = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def pair_receipt(folder, case, seed):
    """Locate a case journal without trusting tool or scenario strings as filenames."""
    return Path(folder) / "progress" / (digest([case["id"], seed]) + ".json")
