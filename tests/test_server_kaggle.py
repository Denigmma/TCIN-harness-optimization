"""Verify the deployable pilot archive, checkpoint discovery and database recovery."""

import ast
import base64
import hashlib
import io
import json
import sqlite3
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient

from testing.server.app import create_app
from testing.server.bundle import ROOT, source_bundle
from testing.server.kaggle import backup_database, checkpoint_index, restore_database
from testing.server.store import Store


def test_kaggle_checkpoint_ids_and_restore(tmp_path):
    mounted = tmp_path / "input"
    folder = mounted / "training/output/checkpoint"
    folder.mkdir(parents=True)
    (folder / "adapter").mkdir()
    (folder / "adapter/adapter_config.json").write_text("{}")
    (folder / "adapter/adapter_model.safetensors").write_bytes(b"adapter fixture")
    (folder / "heads.safetensors").write_bytes(b"head fixture")
    (folder / "model.json").write_text(
        json.dumps(
            {"format": 1, "encoder": {"model_id": "sample/model", "variant": "full"}}
        )
    )
    first = checkpoint_index(mounted, tmp_path / "index1")
    folder.rename(folder.with_name("moved"))
    rerun = checkpoint_index(mounted, tmp_path / "index2")
    assert len(first) == 1 and first == rerun
    assert (
        tmp_path / "index2" / first[0] / "adapter/adapter_model.safetensors"
    ).is_file()

    source = tmp_path / "original.sqlite3"
    store = Store(source)
    token, _ = store.login("Tester", "")
    user = store.identify(token)["id"]
    chat = store.create_chat(user, "offline-scripted", "native", "demo")
    snapshot = mounted / "saved/tcin-pilot/pilot.sqlite3"
    backup_database(source, snapshot)
    restored = tmp_path / "next/pilot.sqlite3"
    restore_database(restored, tmp_path / "empty", mounted)
    resumed = Store(restored)
    assert resumed.identify(token)["id"] == user
    assert resumed.list_chats(user)[0]["id"] == chat
    with sqlite3.connect(snapshot) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_notebook_archive_and_optional_invitation(tmp_path, monkeypatch):
    book = json.loads(
        (Path(__file__).resolve().parents[1] / "notebooks/pilot.ipynb").read_text()
    )
    namespace = {}
    for c in book["cells"]:
        if c["cell_type"] == "code":
            tree = ast.parse("".join(c["source"]), filename=c["id"])
            if c["id"] == "archive":
                namespace.update(
                    {
                        assignment.targets[0].id: ast.literal_eval(assignment.value)
                        for assignment in tree.body
                    }
                )
    blob = base64.b64decode(namespace["ARCHIVE"])
    assert blob == source_bundle(ROOT), (
        "Rebuild notebooks/pilot.ipynb after changing the bundled sources"
    )
    assert hashlib.sha256(blob).hexdigest() == namespace["ARCHIVE_SHA256"]
    with ZipFile(io.BytesIO(blob)) as bundle:
        names = bundle.namelist()
        assert (
            "testing/server/static/index.html" in names
            and "src/tcin_model/predict.py" in names
        )
        assert not any(
            ".env" in name or name.endswith((".sqlite3", ".ipynb", ".safetensors"))
            for name in names
        )

    monkeypatch.setenv("TCIN_PILOT_INVITE", "only-the-cohort")
    with TestClient(create_app(tmp_path / "gated.sqlite3")) as client:
        assert client.get("/health").status_code == 200
        assert (
            client.post(
                "/api/login", json={"name": "Someone", "consent": True}
            ).status_code
            == 403
        )
        assert client.get("/join/incorrect").status_code == 404
        assert client.get("/join/only-the-cohort").status_code == 200
        assert (
            client.post(
                "/api/login", json={"name": "Tester", "consent": True}
            ).status_code
            == 200
        )


def test_pilot_is_loopback_only(tmp_path, monkeypatch):
    """Keep the notebook service local and reject the retired publication flag."""
    import pytest

    from testing.server import kaggle

    events = []
    captured = {}

    class Process:
        ended = False

        def poll(self):
            return 0 if self.ended else None

        def terminate(self):
            events.append("terminate")
            self.ended = True

        def wait(self, timeout=None):
            return 0

    def start(args, *, cwd, env):
        assert args[args.index("--host") + 1] == "127.0.0.1"
        assert "--no-proxy-headers" in args
        captured.update(env)
        events.append("uvicorn")
        return Process()

    def ready(*args, **kwargs):
        events.append("health")
        reply = io.BytesIO(
            json.dumps({"instance": captured["TCIN_PILOT_INSTANCE"]}).encode()
        )
        reply.status = 200
        return reply

    monkeypatch.setattr(kaggle.subprocess, "Popen", start)
    monkeypatch.setattr(kaggle, "urlopen", ready)
    pilot = kaggle.PilotSession(
        project=tmp_path,
        temporary=tmp_path / "tmp",
        output=tmp_path / "out",
        mounted=tmp_path / "in",
    )
    monkeypatch.setattr(pilot, "backup", lambda: events.append("backup"))
    with pytest.raises(TypeError):
        pilot.start(tunnel=True)
    assert not events
    assert pilot.start() == "http://127.0.0.1:8000"
    pilot.close()
    assert events == ["uvicorn", "health", "backup", "terminate"]
    assert "OPENROUTER_API_KEY" not in captured and captured["TCIN_ENABLE_LIVE"] == "0"
