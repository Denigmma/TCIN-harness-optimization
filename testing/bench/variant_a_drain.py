"""Cooperative admissions control for one local ordinary GPU-wave dispatcher."""

import fcntl
import os
import time
import uuid
from contextlib import contextmanager

from testing.bench import journal


class OperatorDrain(Exception):
    """No more admissions; every already submitted future has been consumed."""

    def __init__(self, block, completed, holds):
        super().__init__("The operator requested a local dispatcher drain")
        self.block, self.completed, self.holds = block, completed, list(holds)


@contextmanager
def _admission_lock(folder):
    with (folder / "admission.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


class DispatcherControl:
    """Bind the operator request and every future submission to the same short lock."""

    def __init__(self, study, design):
        self.folder = study / "dispatcher"
        self.identity = {
            "pid": os.getpid(),
            "run_id": uuid.uuid4().hex,
            "design_sha256": journal.digest(design),
        }
        self.path = self.folder / ("drain-" + self.identity["run_id"] + ".json")

    def __enter__(self):
        journal.durable_directory(self.folder)
        with _admission_lock(self.folder):
            self.lease = (self.folder / "wave-owner.lock").open("a")
            try:
                fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                journal.save(self.folder / "active.json", self.identity)
            except BaseException:
                self.lease.close()
                raise
        return self

    def __exit__(self, *_):
        with _admission_lock(self.folder):
            self.lease.close()

    def requested(self):
        if not self.path.exists():
            return False
        if journal.read_json(self.path)["target"] != self.identity:
            raise ValueError("Dispatcher drain request has an invalid identity")
        return True

    def checkpoint(self, block=0, completed=0, holds=()):
        if self.requested():
            raise OperatorDrain(block, completed, holds)

    @contextmanager
    def block_boundary(self, block, completed, holds):
        """Order a normal block seal atomically with an operator request."""
        with _admission_lock(self.folder):
            self.checkpoint(block, completed, holds)
            yield

    def close_admissions(self):
        """Close the request window atomically with the normal end of the run."""
        with _admission_lock(self.folder):
            self.checkpoint()
            self.lease.close()

    def submit(self, pool, run, job):
        with _admission_lock(self.folder):
            return None if self.requested() else pool.submit(run, job)


def request_drain(study, design, *, pid, run_id):
    """Publish one local request only while the matching dispatcher owns the OS lease."""
    folder = study / "dispatcher"
    if not (folder / "active.json").is_file():
        raise ValueError("No compatible ordinary GPU-wave dispatcher has registered")
    with _admission_lock(folder):
        current = journal.read_json(folder / "active.json")
        target = {"pid": pid, "run_id": run_id, "design_sha256": journal.digest(design)}
        if current != target:
            raise ValueError(
                "Requested PID, run ID or frozen design differs from the active dispatcher"
            )
        with (folder / "wave-owner.lock").open("r") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError(
                    "The requested dispatcher has already released its lease"
                )
        path = folder / ("drain-" + run_id + ".json")
        if not path.exists():
            journal.save(path, {"target": target, "requested_utc": time.time()})
        record = journal.read_json(path)
        if record["target"] != current:
            raise ValueError("An existing drain request has an invalid identity")
        return record
