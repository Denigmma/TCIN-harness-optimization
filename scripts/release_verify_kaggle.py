"""Verify the Kaggle public export, including downloaded dataset and model files."""

import argparse
import csv
import hashlib
import json
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from release_kaggle_runs import (
    DATA,
    DEST,
    INFO,
    PRIMARY,
    RUNS,
    STAGE,
    clean,
    digest,
    opened,
)


def file_hash(path):
    """Hash a local artifact in bounded memory."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_models():
    """Compare every downloaded model file with the tested package."""
    checked = 0
    for manifest in sorted((STAGE / "models").glob("*/SHA256SUMS")):
        folder = manifest.parent
        expected = {
            p.relative_to(folder).as_posix(): file_hash(p)
            for p in folder.rglob("*")
            if p.is_file() and p.name != "model-instance-metadata.json"
        }
        with tarfile.open(INFO / "verify" / folder.name / "tcin.tar.gz") as z:
            got = {p.name: digest(z.extractfile(p).read()) for p in z if p.isfile()}
        assert got == expected, folder.name
        checked += 1
    assert checked == 9
    print("Verified 9 model archives.")


def verify_zip(path):
    """Require a complete exact match after Kaggle repackages the upload."""
    expected = {
        p.relative_to(DEST).as_posix(): file_hash(p)
        for p in DEST.rglob("*")
        if p.is_file() and p.name != "dataset-metadata.json"
    }
    with zipfile.ZipFile(path) as z:
        got = {}
        for member in z.infolist():
            if member.is_dir():
                continue
            assert member.filename not in got
            with z.open(member) as f:
                got[member.filename] = hashlib.file_digest(f, "sha256").hexdigest()
    assert got.keys() == expected.keys(), sorted(got.keys() ^ expected.keys())[:20]
    assert got == expected, [k for k in got if got[k] != expected[k]][:20]
    print(f"Verified {len(got)} downloaded files. Archive bytes {path.stat().st_size}.")


def verify_index():
    """Check all public checksums, trace links, observable answers and cell joins."""
    with zipfile.ZipFile(INFO / "tcin-harness-optimization.zip") as old:
        for name in old.namelist():
            assert old.read(name) == (DEST / name).read_bytes(), name
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        assert h == file_hash(DATA / name), name
    db = opened(DATA / PRIMARY / "outcomes.sqlite3")
    assert db.execute("SELECT COUNT(*) FROM combined_panel").fetchone() == (11520,)
    assert db.execute("""SELECT COUNT(*) FROM (
        SELECT actor,harness,case_id FROM episodes GROUP BY 1,2,3
        HAVING COUNT(*)=4 AND COUNT(DISTINCT condition)=4
    )""").fetchone() == (2880,)
    refs = defaultdict(list)
    for episode, trace, grade in db.execute(
        "SELECT episode_id,trace_ref,grade_ref FROM turns"
    ):
        refs[episode].append((trace, grade))
    expected = {
        PRIMARY + "/" + p: (i, h, n, count)
        for i, p, h, n, count in db.execute(
            "SELECT episode_id,receipt_path,receipt_sha256,receipt_bytes,turn_count FROM episodes"
        )
    }
    repeats = {
        p
        for (p,) in db.execute(
            "SELECT retry_receipt FROM extension_plan WHERE length(retry_receipt)>0"
        )
    }
    assert len(repeats) == 653
    with (DATA / "trace-index.csv").open() as f:
        index = {r["path"]: r for r in csv.DictReader(f)}
    turns = 0
    retry_turns = 0
    events = 0
    with zipfile.ZipFile(DATA / "traces.tcin") as z:
        assert set(z.namelist()) == set(index)
        assert (set(expected) | repeats) <= set(index)
        for path, row in index.items():
            raw = z.read(path)
            assert digest(raw) == row["public_sha256"] and len(raw) == int(
                row["public_bytes"]
            )
            if path not in expected and path not in repeats:
                continue
            original = (RUNS / path).read_bytes()
            assert digest(original) == row["source_sha256"]
            source = json.loads(original)
            obj = json.loads(raw)
            assert len(obj["turns"]) == len(source["turns"])
            for before, after in zip(source["turns"], obj["turns"], strict=True):
                for key in ("answer", "state", "grade", "status"):
                    assert before.get(key) == after.get(key), (path, key)
                for a, b in zip(before["trace"], after["trace"], strict=True):
                    events += 1
                    for key in ("event", "arguments", "observation", "tool", "seconds"):
                        assert a.get(key) == b.get(key), (path, key)
                for key in ("trace", "history"):
                    assert clean(before.get(key)) == after.get(key), (path, key)
            if path in repeats:
                retry_turns += len(obj["turns"])
                continue
            episode, sha, size, count = expected[path]
            assert sha == digest(raw) and size == len(raw)
            assert count == len(obj["turns"]) == len(refs[episode])
            for pair in refs[episode]:
                for ref in pair:
                    name, pointer = ref.split("#", 1)
                    assert PRIMARY + "/" + name == path
                    value = obj
                    for part in pointer.strip("/").split("/"):
                        if isinstance(value, list):
                            value = value[int(part)]
                        elif part == "grade" and part not in value:
                            assert value["status"] != "completed"
                            value = None
                        else:
                            value = value[part]
            turns += count
    assert (turns, retry_turns, events) == (21485, 1071, 145074)
    db.execute(
        "ATTACH DATABASE ? AS ledger",
        ((DATA / PRIMARY / "billing.sqlite3").resolve().as_uri() + "?mode=ro",),
    )
    print("Paired cells, answers, histories, traces and rubric links checked.")
    for key, counts in [
        ("billing_id", (11520, 11520, 67768)),
        ("retry_billing_id", (653, 653, 3263)),
    ]:
        joined = db.execute(f"""SELECT COUNT(DISTINCT e.{key}),COUNT(DISTINCT p.episode_id),COUNT(p.id)
            FROM combined_panel e LEFT JOIN ledger.paid_requests p ON p.episode_id=e.{key}
            WHERE length(e.{key})>0""").fetchone()
        assert joined == counts, (key, joined)
        print(key, joined)
    for name in ("billing.sqlite3", "advisor/remote.sqlite3", "outcomes.sqlite3"):
        private = opened(RUNS / PRIMARY / name)
        public = opened(DATA / PRIMARY / name)
        schema = (
            "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
        )
        assert private.execute(schema).fetchall() == public.execute(schema).fetchall()
        assert public.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not public.execute("PRAGMA foreign_key_check").fetchall()
        for (table,) in private.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ):
            sql = f'SELECT COUNT(*) FROM "{table}"'
            expected_count = (
                0
                if table in {"paid_metadata", "local_transition"}
                else private.execute(sql).fetchone()[0]
            )
            assert expected_count == public.execute(sql).fetchone()[0]
        print(name, "schema, counts and integrity verified")
        public.close()
        private.close()
    with zipfile.ZipFile(DATA / "advice.tcin") as z:
        assert len(z.namelist()) == 26486
        assert z.testzip() is None
    db.close()


def main():
    """Run a local verification or compare a downloaded Kaggle version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--download", type=Path)
    args = parser.parse_args()
    if args.models:
        verify_models()
    elif args.download:
        verify_zip(args.download)
    else:
        verify_index()


if __name__ == "__main__":
    main()
