"""Exercise blind paired turns, participant isolation and attachment processing."""

import base64
import csv
import io
import json
import sqlite3
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from testing.server.app import create_app
from testing.server.export import export_votes
from testing.server.files import prepare_file
from testing.server.render import render_answer


class TestRunner:
    """Return identifiable branch histories privately without leaking assignment."""

    __test__ = False

    def __init__(self):
        self.fail = False
        self.calls = []

    def catalog(self):
        return {
            "harnesses": [{"id": "native", "label": "Native"}],
            "actors": [
                {
                    "id": "offline-scripted",
                    "label": "Offline",
                    "input_modalities": ["text"],
                }
            ],
            "advisors": [{"id": "demo", "label": "Demo"}],
            "issues": {"facts": "Facts"},
        }

    def run(self, *, advisor, history, state, message, attachments, **kwargs):
        self.calls.append((advisor, list(history)))
        if self.fail and advisor:
            raise RuntimeError("do not send provider messages to respondents")
        assert all(m["arm"] == advisor for m in history)
        return {
            "answer": "**ok** <script>alert(1)</script> $x^2$",
            "history": history + [{"arm": advisor}],
            "state": {"count": len(history) + 1},
            "trace": [message],
            "metrics": {"steps": 1},
        }


@pytest.fixture()
def pilot(tmp_path):
    path = tmp_path / "pilot.db"
    runner = TestRunner()
    app = create_app(path, runner)
    with TestClient(app) as client:
        login = client.post(
            "/api/login", json={"consent": True, "name": "Tester"}
        ).json()
        chat = client.post(
            "/api/chats",
            json={"actor": "offline-scripted", "harness": "native", "advisor": "demo"},
        ).json()["id"]
        yield client, app, chat, runner, path, login["recovery"]


def turn(client, chat, i, **overrides):
    body = {"request_id": f"request-{i:04}", "message": f"Question {i}", **overrides}
    return client.post(f"/api/chats/{chat}/turns", json=body)


def test_private_history_and_device_recovery(pilot):
    client, app, chat, _, _, key = pilot
    with TestClient(app) as stranger:
        assert (
            stranger.post(
                "/api/login", json={"name": "New", "consent": False}
            ).status_code
            == 422
        )
        assert stranger.get("/api/chats/" + chat).status_code == 401
        assert (
            stranger.post(
                "/api/login", json={"consent": True, "name": "Tester"}
            ).status_code
            == 401
        )
        stranger.post("/api/login", json={"consent": True, "name": "Someone"})
        assert stranger.get("/api/chats/" + chat).status_code == 404
        assert (
            stranger.post(
                "/api/login", json={"consent": True, "name": "tester", "recovery": key}
            ).status_code
            == 200
        )
        assert stranger.get("/api/chats/" + chat).status_code == 200
    cross = client.post(
        "/api/logout", json={}, headers={"origin": "https://unrelated.example"}
    )
    assert cross.status_code == 403
    assert client.get("/api/me").status_code == 200


def test_idempotence_isolated_arms_vote_and_limit(pilot, tmp_path):
    client, _, chat, runner, path, _ = pilot
    result = turn(client, chat, 1).json()
    assert "active_side" not in result
    assert result["turns"][0]["a"].startswith("<p><strong>ok</strong>")
    assert "<script>" not in result["turns"][0]["a"]
    assert turn(client, chat, 1).status_code == 200 and len(runner.calls) == 2
    assert turn(client, chat, 1, message="different").status_code == 409
    url = f"/api/chats/{chat}/votes"
    early = {"seq": 5, "winner": "a"}
    assert client.post(url, json=early).status_code == 409
    for i in range(2, 11):
        assert turn(client, chat, i).json()["turns"][-1]["status"] == "done"
        if i >= 5:
            assert (
                client.post(
                    url, json={"seq": i, "winner": "tie", "tags": {"a": ["facts"]}}
                ).status_code
                == 200
            )
    assert turn(client, chat, 11).status_code == 409
    assert client.get("/api/me").json()["chats"][0]["completed"] == 10
    out = tmp_path / "pilot.csv"
    export_votes(path, out)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1 and rows[0]["preference"] == "tie"
    assert json.loads(rows[0]["metrics_tcin"])["steps"] == 10


def test_partial_failure_retry_and_fenced_lease(pilot):
    client, _, chat, runner, path, _ = pilot
    runner.fail = True
    t = turn(client, chat, 1).json()["turns"][0]
    assert t["status"] == "retry" and t["a"] is None and t["b"] is None
    assert "provider" not in t["error"]
    assert turn(client, chat, 2).status_code == 409
    with sqlite3.connect(path) as db:
        db.execute("UPDATE turns SET lease='prior-run',expires=9999999999")
    url = f"/api/chats/{chat}/turns/request-0001/retry"
    assert client.post(url, json={}).status_code == 409
    with sqlite3.connect(path) as db:
        db.execute("UPDATE turns SET expires=0")
    runner.fail = False
    assert client.post(url, json={}).json()["turns"][0]["status"] == "done"
    assert len(runner.calls) == 3
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT count(*) FROM attempts WHERE status='done'").fetchone()[
                0
            ]
            == 2
        )
        assert (
            db.execute(
                "SELECT error_type FROM attempts WHERE status='failed'"
            ).fetchone()[0]
            == "RuntimeError"
        )


def test_uploads_and_safe_markdown(pilot):
    client, _, chat, *_ = pilot

    def enc(data):
        return base64.b64encode(data).decode()

    assert prepare_file("note.md", enc(b"Hello"))["text"] == "Hello"
    ledger = {"name": "records.csv", "body": enc(b"tag,quantity\nOK,3")}
    assert prepare_file(ledger["name"], ledger["body"])["text"].endswith("OK,3")
    assert turn(client, chat, 5, files=[ledger]).json()["turns"][-1]["files"] == [
        "records.csv"
    ]
    assert prepare_file("records.tsv", enc(b"x\ty\n1\t2"))["text"].startswith("x\ty")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Word</w:t></w:r></w:p></w:document>',
        )
    assert prepare_file("f.docx", enc(stream.getvalue()))["text"] == "Word"
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf = PdfWriter()
    page = pdf.add_blank_page(width=200, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    contents = DecodedStreamObject()
    contents.set_data(b"BT /F1 12 Tf 10 120 Td (PDF example) Tj ET")
    page[NameObject("/Contents")] = contents
    pdf_bytes = io.BytesIO()
    pdf.write(pdf_bytes)
    assert "PDF example" in prepare_file("task.pdf", enc(pdf_bytes.getvalue()))["text"]
    pic = io.BytesIO()
    Image.new("RGB", (3, 3)).save(pic, "PNG")
    file = {"name": "sample.png", "body": enc(pic.getvalue())}
    assert prepare_file(file["name"], file["body"])["data_url"].startswith(
        "data:image/jpeg"
    )
    assert turn(client, chat, 1, files=[file]).status_code == 422
    assert (
        turn(
            client, chat, 1, files=[{"name": "x.docx", "body": enc(b"not a docx")}]
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/chats/{chat}/turns",
            content=b"x" * 9_000_001,
            headers={"content-type": "application/json"},
        ).status_code
        == 413
    )
    md = render_answer(
        "<img src=x onerror=bad> ![remote](https://example.com/track) $x^2$ \n\n`$code$`"
    )
    assert "<img" not in md and '<span class="math inline">x^2</span>' in md
    assert "<code>$code$</code>" in md
