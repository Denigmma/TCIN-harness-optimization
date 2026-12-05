"""Private archive tests use temporary synthetic files and no study credentials."""

import fcntl
import io
import json
import sqlite3
import stat
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from scripts import variant_a_extension_archive as arc


def put(path, text="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def locks(root):
    for tree in (root, arc.x.history.child_of(root)):
        put(tree / "dispatcher/.run.lock", "")
        put(tree / "billing.sqlite3.lock", "")


def test_busy_dispatch_or_billing_blocks_even_partial(tmp_path):
    root = tmp_path / "study"
    locks(root)
    for path in (
        root / "dispatcher/.run.lock",
        arc.x.history.child_of(root) / "billing.sqlite3.lock",
    ):
        with path.open("rb") as held:
            fcntl.flock(held, fcntl.LOCK_SH)
            with pytest.raises(ValueError, match="active"):
                arc.seal(root, tmp_path / "busy.zip", allow_partial=True)
        assert not (tmp_path / "busy.zip").exists()


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        "/absolute",
        "a//b",
        "a\\b",
        "a/.env",
        "secrets.json",
        "api-key.json",
        "C:/file",
    ],
)
def test_refuse_unsafe_names(name):
    with pytest.raises(ValueError):
        arc.safe_name(name)


def test_refuse_links_even_inside_parent_or_zip(tmp_path):
    outside = put(tmp_path / "outside/value.json")
    (tmp_path / "alias").symlink_to(outside.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        arc.selected(tmp_path, ("alias/*.json",))
    (tmp_path / "other.json").symlink_to(outside)
    with pytest.raises(ValueError, match="link"), arc.reader(tmp_path / "other.json"):
        pytest.fail("Read a symbolic link")
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        member = arc.zip_member("linked")
        member.external_attr = (stat.S_IFLNK | 0o600) << 16
        z.writestr(member, "target")
    with pytest.raises(ValueError, match="unsafe"):
        arc.verify(path, arc.x.history.sha(path))


def test_secret_split_between_chunks_is_rejected_without_echo(monkeypatch):
    monkeypatch.setattr(arc, "CHUNK", 16)
    for marker in (
        b"sk-or-v1-" + b"X" * 48,
        b'{"api_key":"syntheticValue123"}',
        b"Authorization: Bearer " + b"X" * 32,
        b"-----BEGIN PRIVATE KEY-----",
    ):
        with pytest.raises(ValueError, match="credential") as exc:
            arc.transfer(io.BytesIO(b" " * 12 + marker))
        assert "syntheticValue" not in str(exc.value)
    arc.screen(b"task-" + b"f" * 64)


def test_compact_preserves_wal_rows_and_drops_deleted_bytes(tmp_path):
    source = tmp_path / "ledger"
    target = tmp_path / "copy"
    with closing(sqlite3.connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA secure_delete=OFF")
        db.execute("CREATE TABLE charges(id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO charges VALUES(1,'deleted-sensitive-value')")
        db.commit()
        db.execute("DELETE FROM charges")
        db.execute("INSERT INTO charges VALUES(2,'kept')")
        db.commit()
        arc.compact(source, target)
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert b"deleted-sensitive-value" not in target.read_bytes()
    with arc.x.history.db(target) as db:
        assert tuple(db.execute("SELECT * FROM charges").fetchone()) == (2, "kept")
    with closing(sqlite3.connect(source)) as db:
        db.execute(
            "INSERT INTO charges VALUES(3,?)", ("a" * 8192 + " Bearer " + "X" * 64,)
        )
        db.commit()
    with pytest.raises(ValueError, match="credential"):
        arc.compact(source, tmp_path / "unsafe")


def test_only_selected_files_and_prediction_fields(tmp_path):
    for name in (
        "extension/runtime-transition-2.json",
        "extension/backups/ledger.sqlite3",
        "extension/.env",
        "extension/weights.bin",
        "extension/kaggle.json",
        "advisor/sessions/one/controller.json",
    ):
        put(tmp_path / name)
    assert arc.selected(tmp_path, arc.EXTENSION_FILES) == {
        Path("extension/runtime-transition-2.json")
    }
    path = tmp_path / "jobs.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE jobs(id,created,claimed_at,result,owner,payload)")
        db.execute(
            "INSERT INTO jobs VALUES('a',1,2,?,'hidden-owner','hidden-payload')",
            (json.dumps({"id": "a", "value": 3}),),
        )
        db.commit()
    target = tmp_path / "predictions.jsonl"
    assert arc.predictions(path, target) == 1
    assert json.loads(target.read_text()) == {
        "id": "a",
        "created": 1,
        "claimed_at": 2,
        "result": {"id": "a", "value": 3},
    }


def test_interruption_reference_and_prediction_hash(tmp_path):
    arm = tmp_path / "arms/a/h/c"
    saved = {"id": "f-1", "status": "infrastructure_error"}
    digest = arc.x.journal.digest(saved)
    put(
        arm / "receipts/f-1.json",
        json.dumps({"id": "f-1", "recovery": [{"archive_sha256": digest}]}),
    )
    with pytest.raises(ValueError, match="Missing"):
        arc.validate_artifacts(tmp_path)
    path = put(arm / "attempts/f-1" / (digest + ".json"), json.dumps(saved))
    arc.validate_artifacts(tmp_path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="Interruption hash"):
        arc.validate_artifacts(tmp_path)
    path.write_text(json.dumps(saved))
    put(
        tmp_path / "extension/advice/aa/aa.json",
        json.dumps({"data": {}, "sha256": "bad"}),
    )
    with pytest.raises(ValueError, match="Prediction"):
        arc.validate_artifacts(tmp_path)


def test_publish_private_non_overwriting_and_detect_corruption(tmp_path, monkeypatch):
    root = tmp_path / "study"
    locks(root)

    def stage(study, folder, *, allow_partial):
        assert study == root and not allow_partial
        put(folder / "runs/study/events.jsonl", '{"event":"done"}')
        return {"closed": True}

    monkeypatch.setattr(arc, "stage", stage)
    path = tmp_path / "private.zip"
    result = arc.seal(root, path)
    digest = arc.sidecar(path).read_text().strip()
    assert result == arc.verify(path, digest)
    assert result["files"] == 1 and result["closed"]
    assert all(
        stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (path, arc.sidecar(path))
    )
    with pytest.raises(ValueError, match="new archive"):
        arc.seal(root, path)
    with pytest.raises(ValueError, match="SHA-256"):
        arc.verify(path, "0" * 64)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        arc.verify(path, digest)


def test_recomputed_outer_digest_still_checks_member_hash(tmp_path):
    path = tmp_path / "changed.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(arc.zip_member("receipt.json"), "{}")
        z.writestr(
            arc.zip_member(arc.MANIFEST),
            json.dumps({"files": {"receipt.json": "0" * 64}}),
        )
    with pytest.raises(ValueError, match="Member"):
        arc.verify(path, arc.x.history.sha(path))


def test_portable_tree_separates_shared_prediction_ids_and_excludes_old_ledgers(
    tmp_path, monkeypatch
):
    """Exercise all staging and publication logic on a tiny private fixture."""
    root = tmp_path / "project"
    study = root / "runs/test"
    child = arc.x.history.child_of(study)
    locks(study)
    for tree in (study, child):
        put(tree / "events.jsonl")
    for name in ("design", "registry", "runtime", "quotes"):
        put(study / "extension" / (name + ".json"))
    put(study / "combined-panel.csv")
    put(child / "paired-files.csv")
    put(child / "billing.sqlite3", "forbidden duplicate")
    put(study / "extension/backups/old.json", "forbidden duplicate")
    put(study / "advisor/sessions/old/credentials.json", "forbidden secret")
    (child / "advisor").symlink_to(study / "advisor", target_is_directory=True)
    monkeypatch.setattr(arc.x, "ROOT", root)
    for attr, name in (
        ("FROZEN", "base.json"),
        ("CONFIG", "config.json"),
        ("ROUTES", "routes.json"),
    ):
        monkeypatch.setattr(arc.x, attr, put(root / name))
    monkeypatch.setattr(arc.x, "DATA", root / "data")
    for name in ("manifest.json", "original/cases.jsonl", "annotated/outcomes.jsonl"):
        put(root / "data" / name)
    with closing(sqlite3.connect(study / "billing.sqlite3")) as db:
        db.execute("CREATE TABLE extension_scopes(opened)")
        db.execute("CREATE TABLE paid_requests(status)")
    jobs = [("actor", "h", arm, "example-01") for arm in ("old", "new")]
    with closing(sqlite3.connect(study / "outcomes.sqlite3")) as db:
        db.execute(
            "CREATE TABLE extension_plan(actor,harness,condition,case_id,coverage_group)"
        )
        db.executemany(
            "INSERT INTO extension_plan VALUES(?,?,?,?,?)",
            [(*jobs[0], "original"), (*jobs[1], "new_4b")],
        )
        db.commit()
    ident = "a" * 64
    prior = {
        "intervene": True,
        "strategy": "GATHER",
        "tool": "read",
        "feedback": "0.74",
        "estimated_effect": 0.01,
    }
    later = {**prior, "feedback": "0.75", "estimated_effect": 0.02}
    with closing(sqlite3.connect(study / "advisor/remote.sqlite3")) as db:
        db.execute("CREATE TABLE jobs(id,created,claimed_at,result,owner)")
        db.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?)",
            (
                ident,
                1,
                2,
                json.dumps({"id": ident, "gpu": "T4", "value": prior}),
                "excluded-owner",
            ),
        )
        db.commit()
    item = {"item": {"id": ident, "tier": "model"}, "value": later}
    put(
        study / "extension/advice/aa" / (ident + ".json"),
        json.dumps({"data": item, "sha256": arc.x.journal.digest(item)}),
    )

    def receipt(tree, job, value):
        path = arc.x.store._path(job)
        event = {"advisor": {**value, "remote_advisor": {"id": ident}}}
        put(tree / path, json.dumps({"id": job[-1], "turns": [{"trace": [event]}]}))
        return path

    original = receipt(study, jobs[0], prior)
    added = receipt(study, jobs[1], later)
    repeat = receipt(child, (*jobs[0][:3], "retry1-example-01"), prior)
    monkeypatch.setattr(arc, "linked_receipts", lambda _: ({original, added}, {repeat}))
    result = {
        "closed": True,
        "observed": 2,
        "planned": 2,
        "billing": {"activated": True},
    }
    monkeypatch.setattr(arc.report, "build", lambda _: result)
    monkeypatch.setattr(arc.report, "render", lambda _: "report")
    put(study / "extension/analysis/extension-report.json", json.dumps(result))
    put(study / "extension/analysis/extension-report.md", "report")
    path = tmp_path / "bundle.zip"
    manifest = arc.seal(study, path)
    evidence = manifest["prediction_evidence"]
    assert evidence["verified_events"] == {
        "original": 1,
        "extension": 1,
        "selected_repeats": 1,
    }
    overlap = evidence["by_tier_and_original_device"]["model / T4"]
    assert overlap["changed_feedback"] == 1 and overlap["changed_decision"] == 0
    with zipfile.ZipFile(path) as z:
        assert "runs/test-retry-once/" + repeat.as_posix() in z.namelist()
        assert [n for n in z.namelist() if n.endswith(".sqlite3")] == [
            "runs/test/billing.sqlite3",
            "runs/test/outcomes.sqlite3",
        ]
        assert not any("backups" in n or "sessions" in n for n in z.namelist())
        assert b"excluded-owner" not in z.read("runs/test/advisor/predictions.jsonl")
    receipt(study, jobs[1], prior)
    with pytest.raises(ValueError, match="acquisition-period"):
        arc.seal(study, tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()


def test_corrupt_member_crc_fails_even_with_fresh_outer_digest(tmp_path):
    path = tmp_path / "crc.zip"
    payload = b"unique-original-content"
    with zipfile.ZipFile(path, "w") as z:
        info = arc.zip_member("receipt.json")
        info.compress_type = zipfile.ZIP_STORED
        z.writestr(info, payload)
        z.writestr(
            arc.zip_member(arc.MANIFEST),
            json.dumps({"files": {"receipt.json": "0" * 64}}),
        )
    path.write_bytes(path.read_bytes().replace(payload, b"x" * len(payload)))
    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        arc.verify(path, arc.x.history.sha(path))
