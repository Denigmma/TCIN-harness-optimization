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
