"""Exercise private packet binding, recovery and atomic publication without networks or GPU."""

import base64
import io
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import remote_advisor as cli
from scripts import remote_advisor_supervisor as waves
from scripts.remote_advisor_batch import reconcile_batch
from scripts.remote_advisor_kaggle import create_stage
from tcin_harness import remote_advisor_worker as worker
from tcin_harness.remote_advisor import AdvisorQueue
from tcin_harness.remote_advisor_crypto import FILE_TRANSPORT


def native(items):
    """Return schema-complete fixture outputs for the transport checks."""
    out = []
    for item in items:
        tools = {"NO_TOOL": 1.0, **{t["name"]: 0.0 for t in item["record"]["tools"]}}
        strategies = dict.fromkeys(("GATHER", "RETRY", "CONTINUE", "REPLAN"), 0.25)
        value = {
            "tool": "NO_TOOL",
            "strategy": "CONTINUE",
            "feedback": "",
            "intervene": False,
            "tools": dict.fromkeys(strategies, tools),
            "strategies": strategies,
            "aspects": [0.5] * 4,
        }
        out.append(
            {"id": item["id"], "gpu": "fixture", "gpu_seconds": 0.3, "value": value}
        )
    return out


def unpack(stage):
    """Inspect the same immutable notebook archive that a real private submission uses."""
    metadata = json.loads((stage / "kernel-metadata.json").read_bytes())
    assert metadata["is_private"] is True and metadata["enable_gpu"]
    book = json.loads((stage / "remote-advisor.ipynb").read_bytes())
    source = "".join(book["cells"][1]["source"])
    blob = base64.b64decode(
        re.search(r'blob = base64.b64decode\("([^"]+)"\)', source)[1]
    )
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        code = archive.read("tcin_harness/remote_advisor_worker.py")
        assert b"urlopen" not in code and b"socket" not in code
        return json.loads(archive.read("remote.json"))


def test_only_fixed_private_file_packaging(tmp_path):
    with pytest.raises(ValueError):
        create_stage({"mode": "warm", "url": "https://example.org"}, tmp_path)
    with pytest.raises(ValueError):
        create_stage(
            {
                "mode": "batch",
                "transport": FILE_TRANSPORT,
                "session": "a" * 32,
                "items": [],
                "probe_ids": [],
                "env": {},
            },
            tmp_path,
        )


@pytest.mark.parametrize(
    "failure", ["ambiguous", "download", "commit", "tamper", "terminal"]
)
def test_recover_pinned_file_before_any_ordinary_result(tmp_path, monkeypatch, failure):
    q = AdvisorQueue(tmp_path)
    waves.install_clock(q.home)
    ordinary = cli.smoke_items("actual")[:2]
    q.submit(ordinary)
    args = SimpleNamespace(
        batch_size=20,
        max_seconds=1200,
        queue_seconds=1800,
        free_reserve_seconds=300,
        recover_version=None,
        publish_probe_to=tmp_path / "shared.json",
    )
    uploads = []
    evaluated = []
    output = tmp_path / "kaggle.json"

    def evaluate(self, items):
        evaluated.append(len(items))
        return native(items)

    monkeypatch.setattr(worker.LoadedAdvisors, "evaluate", evaluate)

    def launch(stage, seconds, free_reserve):
        assert seconds == 2100 and free_reserve == 300
        uploads.append(unpack(stage))
        worker.run(uploads[-1], output)
        if failure == "ambiguous":
            raise TimeoutError("Lost upload acknowledgement")
        return 42

    first = True

    def api(command, action, pin, *options):
        nonlocal first
        assert command == "kernels" and pin == "owner/private/42"
        if action == "pull":
            archive = Path(options[1])
            source = archive.parent / "stage/remote-advisor.ipynb"
            (archive / "remote-advisor.ipynb").write_bytes(source.read_bytes())
            cli.atomic(
                archive / "kernel-metadata.json",
                {
                    "id": "owner/private",
                    "is_private": True,
                    "code_file": "remote-advisor.ipynb",
                },
            )
            return SimpleNamespace(returncode=0)
        if action == "status":
            return SimpleNamespace(
                returncode=0,
                stdout="KernelWorkerStatus.ERROR"
                if failure == "terminal"
                else "KernelWorkerStatus.COMPLETE",
            )
        assert action == "output"
        if first and failure == "download":
            first = False
            return SimpleNamespace(returncode=1)
        packet = json.loads(output.read_bytes())
        if failure == "tamper":
            packet["outputs"][-1]["gpu_seconds"] = 17
        cli.atomic(Path(options[1]) / "remote-advisor.json", packet)
        return SimpleNamespace(returncode=0)

    original = q.finish
    if failure == "commit":

        def crash(*args):
            raise RuntimeError("Interrupted local transaction")

        monkeypatch.setattr(q, "finish", crash)

    def run():
        reconcile_batch(
            args,
            q,
            launch=launch,
            kaggle_call=api,
            handle="owner/private",
            persist=cli.atomic,
            probes=cli.smoke_items,
            pending=waves.natural_pending,
            retire=cli.retire_unfinished_probes,
        )

    with pytest.raises((TimeoutError, ValueError, RuntimeError)):
        run()
    assert q.status().get("done", 0) == 0
    if failure == "terminal":
        assert waves.natural_pending(q.home) == {r["id"] for r in ordinary}
        return
    if failure == "tamper":
        return
    if failure == "ambiguous":
        with pytest.raises(RuntimeError, match="Ambiguous"):
            run()
        args.recover_version = 42
    monkeypatch.setattr(q, "finish", original)
    run()
    assert len(uploads) == 1 and evaluated == [2, 2, 2]
    assert q.status() == {"done": 6}
    for row in ordinary:
        v = waves.verify_result(tmp_path, row["id"], row["tier"])
        assert v["transport"] == FILE_TRANSPORT and v["version"] == 42
        assert v["completed_at"] and v["terminal_receipt_sha256"]
    folder = tmp_path / "sessions" / v["session"]
    with q.connect() as db:
        db.execute(
            "UPDATE jobs SET result=json_set(result, '$.gpu_seconds', 999) WHERE id=?",
            (ordinary[0]["id"],),
        )
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_result(tmp_path, ordinary[0]["id"], ordinary[0]["tier"])
    (folder / "remote-advisor.json").write_text("{}")
    with pytest.raises(waves.WaveUnavailable):
        waves.verify_result(tmp_path, ordinary[1]["id"], ordinary[1]["tier"])
