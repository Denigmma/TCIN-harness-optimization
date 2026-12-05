"""Seal a private offline study ZIP after dispatch stops. Never publish this archive.

Run the extension report into extension/analysis first. Use --allow-partial only
for a drained, explicitly incomplete collection. Verify with --verify PATH.zip.
Extract into an empty copy of the matching project for offline reanalysis.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import zipfile
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path, PurePosixPath

from scripts import variant_a_extension_report as report
from testing.bench import variant_a_extension as x
from testing.bench.variant_a_extension import require

MANIFEST = "archive-manifest.json"
CHUNK = 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}")
# Explicit file selection is the first boundary. Reject recognizable credentials
# even inside allowed text, SQLite values and escaped JSON, without logging them.
CREDENTIAL = re.compile(
    rb"sk-(?:or-v1-|proj-|ant-)[a-z0-9_-]{12,}"
    rb"|-----begin [a-z ]*private key-----"
    rb"|bearer[ \t]+[a-z0-9._~+/=-]{12,}"
    rb"""|(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client_secret|private_key|password|authorization|cookie)"""
    rb"""[\\"' ]{0,8}[:=][\\"' ]{0,8}[a-z0-9._~+/=-]{8,}"""
)
GENERIC_KEY = re.compile(
    rb"""(?:^|[\s"'=:])(?:sk-[A-Za-z0-9_-]{20,}|KGAT_[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{36})"""
)
MARKERS = (
    b"sk-",
    b"kgat_",
    b"ghp_",
    b"gho_",
    b"ghu_",
    b"ghs_",
    b"ghr_",
    b"-----begin",
    b"bearer",
    b"key",
    b"token",
    b"secret",
    b"password",
    b"authorization",
    b"cookie",
)
DENY_NAME = re.compile(
    r"(?i)(?:^\.|secret|credential|password|cookie|private.key|api.key|\.env|\.pem|\.key$|token\.json)"
)
ROOT_FILES = (
    "events.jsonl",
    "monitor.jsonl",
    "gpu-evidence.json",
    "grader-audit.json",
    "coreweave-*.json",
    "baidu-approved-terms.json",
    "operator-drain-*.json",
    "price-parking*.json",
    "route-forecast-*.json",
    "quote-*.json",
    "retry-once-handoff.json",
    "wave-supervisor-evidence.json",
    "*reconciliation*.md",
    "protocol/*.json",
    "dispatcher/drain-*.json",
    "qualification/*/*/qualification-stock-*.json",
    "qualification/*/*/qualification-stock-*.interrupted",
    "arms/*/*/*/receipts/*.interrupted",
    "qualification/*/*/attempts/*/*.json",
    "arms/*/*/*/attempts/*/*.json",
)
EXTENSION_FILES = (
    "extension/design.json",
    "extension/registry.json",
    "extension/quotes*.json",
    "extension/runtime*.json",
    "extension/metal-*.json",
    "extension/*transition*.json",
    "extension/*amendment*.json",
    "extension/*decision*.json",
    "extension/*.jsonl",
    "extension/*.watch",
    "extension/advice/*/*.json",
    "extension/analysis/*.json",
    "extension/analysis/*.md",
    "extension/analysis/*.csv",
    "advisor/local/activation.json",
    "advisor/local/sessions/*/session.json",
    "advisor/local/sessions/*/ready.json",
    "advisor/local/sessions/*/results/*.json",
    "advisor/wave-events.jsonl",
    "advisor/inference-metrics.json",
    "advisor/wave-identity.json",
)
REPEAT_FILES = (
    "manifest.json",
    "admissions.json",
    "collection.json",
    "continuation.json",
    "coverage.json",
    "status.json",
)


def safe_name(name):
    """Require a canonical, portable relative path before reading or placing any entry."""
    path = PurePosixPath(name)
    require(
        bool(path.parts)
        and not path.is_absolute()
        and path.as_posix() == name
        and not any(p in {".", ".."} or DENY_NAME.search(p) for p in path.parts)
        and not any(c in name for c in "\\:\x00\r\n"),
        "Unsafe archive member name",
    )
    return Path(*path.parts)


def local(path):
    """Reject symbolic links in the entire existing path, including dangling links."""
    path = Path(path)
    require(".." not in path.parts, "Parent traversal is forbidden")
    path = path.absolute()
    for p in (path, *path.parents):
        require(not p.is_symlink(), "Symbolic link in archive path")
    return path


@contextmanager
def reader(path):
    """Open each component without following symlinks, including the final file."""
    path = local(path)
    with ExitStack() as stack:
        fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        for part in path.parts[1:-1]:
            fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        stream = stack.enter_context(os.fdopen(fd, "rb"))
        require(stat.S_ISREG(os.fstat(fd).st_mode), "Expected an ordinary file")
        yield stream


@contextmanager
def idle(study):
    """Hold the same dispatcher and billing locks as the live runner, without waiting."""
    with ExitStack() as stack:
        for root in (study, x.history.child_of(study)):
            for path in (
                root / "dispatcher/.run.lock",
                root / (x.history.LEDGER + ".lock"),
            ):
                stream = stack.enter_context(reader(path))
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError(
                        "Dispatcher or billing writer is active"
                    ) from error
        yield


def screen(raw):
    """Fail without printing any matched value."""
    lower = raw.lower()
    if b"sk-" in raw or b"gh" in raw or b"KGAT_" in raw:
        require(not GENERIC_KEY.search(raw), "Possible credential in selected content")
    if any(marker in lower for marker in MARKERS):
        require(not CREDENTIAL.search(lower), "Possible credential in selected content")


def transfer(source, target=None, *, inspect=True):
    """Hash a whole stream and screen across chunk boundaries."""
    digest = hashlib.sha256()
    tail = b""
    while chunk := source.read(CHUNK):
        if inspect:
            block = tail + chunk
            screen(block)
            tail = block[-512:]
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
    return digest.hexdigest()


def copy(source, target):
    """Copy only selected regular files into the isolated audit tree."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with reader(source) as src, target.open("xb") as dst:
        transfer(src, dst)


def compact(source, target):
    """Read SQLite through its snapshot API, remove free pages and verify logical values."""
    source = local(source)
    for suffix in ("-wal", "-shm", "-journal"):
        local(str(source) + suffix)
    require(
        source.is_file() and not target.exists(), "Missing database or duplicate backup"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("VACUUM INTO ?", (str(target),))
    with closing(sqlite3.connect(target)) as db:
        require(
            db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete",
            "Could not make a standalone database",
        )
    with x.history.db(target) as db:
        require(
            db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            and db.execute("PRAGMA foreign_key_check").fetchone() is None,
            "Invalid compact database",
        )
        # Large strings can span noncontiguous overflow pages in SQLite.
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            require(
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name),
                "Unexpected database table",
            )
            cursor = db.execute(f'SELECT * FROM "{name}"')
            require(
                not any(DENY_NAME.search(c[0]) for c in cursor.description),
                "Sensitive-looking database column",
            )
            names = {c[0] for c in cursor.description}
            for row in cursor:
                if "key" in names and isinstance(row["key"], str):
                    require(
                        not DENY_NAME.search(row["key"]),
                        "Sensitive-looking metadata key",
                    )
                for value in row:
                    if isinstance(value, (bytes, str)):
                        screen(value.encode() if isinstance(value, str) else value)


def predictions(source, target):
    """Export historical predictions and timing without relay sessions or ownership tokens."""
    source = local(source)
    for suffix in ("-wal", "-shm", "-journal"):
        local(str(source) + suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with x.history.db(source) as db, target.open("xb") as stream:
        for ident, created, claimed, raw in db.execute(
            "SELECT id,created,claimed_at,result FROM jobs WHERE result IS NOT NULL ORDER BY id"
        ):
            result = json.loads(raw)
            require(result["id"] == ident, "Wrong historical prediction identity")
            row = {
                "id": ident,
                "created": created,
                "claimed_at": claimed,
                "result": result,
            }
            line = json.dumps(row, allow_nan=False).encode() + b"\n"
            screen(line)
            stream.write(line)
            count += 1
    return count


def selected(root, patterns):
    """Use narrow glob patterns. Never descend through a symlink encountered in a selection."""
    found = set()
    for pattern in patterns:
        frontier = [root]
        for part in Path(pattern).parts:
            frontier = [
                local(path) for parent in frontier for path in parent.glob(part)
            ]
        for file in frontier:
            relative = file.relative_to(root)
            if not DENY_NAME.search(file.name):
                found.add(safe_name(relative.as_posix()))
    return found


def linked_receipts(staged):
    """Derive paths from study keys. Include only the indexed secondary observations."""
    with x.store._database(staged, readonly=True) as db:
        paths = {
            x.store._path(tuple(r))
            for r in db.execute(
                "SELECT actor,harness,condition,case_id FROM extension_plan"
            )
        }
    child = x.history.child_of(staged)
    repeat_paths = set()
    with (child / "paired-files.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["retry_receipt"]:
                a, h, c, k = report.key(row)
                path = x.store._path((a, h, c, "retry1-" + k))
                require(
                    row["retry_receipt"] == (Path(child.name) / path).as_posix(),
                    "Unexpected repeat path",
                )
                repeat_paths.add(path)
    require(len(paths) == 11520 and len(repeat_paths) == 653, "Wrong study coverage")
    return paths, repeat_paths


def validate_artifacts(root):
    """Verify references to interruption snapshots and hashes inside prediction caches."""
    for path in root.glob("arms/*/*/*/receipts/*.json"):
        record = x.journal.read_json(path)
        require(path.stem == record["id"], "Unexpected receipt ID")
        for event in record.get("recovery", []):
            digest = event.get("archived_gpu_checkpoint", event.get("archive_sha256"))
            require(
                isinstance(digest, str) and HEX.fullmatch(digest),
                "Invalid interruption reference",
            )
            backup = path.parent.parent / "attempts" / path.stem / (digest + ".json")
            if not backup.is_file():
                backup = path.with_suffix(f".{digest}.interrupted")
                require(backup.is_file(), "Missing saved interruption")
                require(
                    x.journal.digest(x.journal.read_json(backup)) == digest,
                    "Changed interrupted extension receipt",
                )
    for pattern in (
        "arms/*/*/*/attempts/*/*.json",
        "qualification/*/*/attempts/*/*.json",
    ):
        for path in root.glob(pattern):
            if HEX.fullmatch(path.stem):
                require(
                    x.journal.digest(x.journal.read_json(path)) == path.stem,
                    "Interruption hash mismatch",
                )
    for path in root.glob("extension/advice/*/*.json"):
        record = x.journal.read_json(path)
        require(
            record["sha256"] == x.journal.digest(record["data"])
            and record["data"]["item"]["id"] == path.stem
            and path.parent.name == path.stem[:2],
            "Prediction cache mismatch",
        )


def check_predictions(study):
    """Join predictions by acquisition period as well as state ID.

    Identical IDs can occur in the historical and supplemental caches even
    when their floating-point predictions differ. The receipt records the
    value actually delivered. Never let one cache overwrite the other.
    """
    fields = ("intervene", "strategy", "tool", "feedback")
    old, new, details, overlap = {}, {}, {}, {}
    for path in study.glob("extension/advice/*/*.json"):
        data = x.journal.read_json(path)["data"]
        value = data["value"]
        new[path.stem] = x.journal.digest(value)
        details[path.stem] = (
            data["item"]["tier"],
            {k: value[k] for k in (*fields, "estimated_effect")},
        )
    with (study / "advisor/predictions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            ident = row["id"]
            earlier = row["result"]["value"]
            old[ident] = x.journal.digest(earlier)
            if ident in new:
                tier, current = details[ident]
                label = tier + " / " + row["result"]["gpu"]
                stats = overlap.setdefault(
                    label,
                    {
                        "shared": 0,
                        "distinct": 0,
                        "changed_decision": 0,
                        "max_abs_effect_delta": 0.0,
                        **{"changed_" + k: 0 for k in fields},
                    },
                )
                stats["shared"] += 1
                stats["distinct"] += int(old[ident] != new[ident])
                stats["changed_decision"] += int(
                    any(
                        current[k] != earlier[k]
                        for k in ("intervene", "strategy", "tool")
                    )
                )
                stats["max_abs_effect_delta"] = max(
                    stats["max_abs_effect_delta"],
                    abs(current["estimated_effect"] - earlier["estimated_effect"]),
                )
                for k in fields:
                    stats["changed_" + k] += int(current[k] != earlier[k])
    with x.store._database(study, readonly=True) as db:
        groups = {
            x.store._path(tuple(row)[:4]): row[4]
            for row in db.execute(
                "SELECT actor,harness,condition,case_id,coverage_group FROM extension_plan"
            )
        }
    counts = {"original": 0, "extension": 0, "selected_repeats": 0}
    for root in (study, x.history.child_of(study)):
        for path in root.glob("arms/*/*/*/receipts/*.json"):
            group = (
                "selected_repeats"
                if root != study
                else (
                    "original"
                    if groups[path.relative_to(root)] == "original"
                    else "extension"
                )
            )
            expected = new if group == "extension" else old
            for turn in x.journal.read_json(path).get("turns", []):
                for event in turn.get("trace", []):
                    value = dict(event.get("advisor") or {})
                    if not value:
                        continue
                    ident = (value.pop("remote_advisor", None) or {}).get("id")
                    require(
                        expected.get(ident) == x.journal.digest(value),
                        "Receipt differs from its acquisition-period prediction",
                    )
                    counts[group] += 1
    shared = old.keys() & new.keys()
    return {
        "verified_events": counts,
        "extension_predictions": len(new),
        "by_tier_and_original_device": overlap,
        "shared_state_ids": len(shared),
        "shared_ids_with_distinct_values": sum(old[k] != new[k] for k in shared),
    }


def stage(study, folder, *, allow_partial):
    """Re-run the offline audit against exactly the files that will be shipped."""
    child = x.history.child_of(study)
    target = folder / "runs" / study.name
    secondary = x.history.child_of(target)
    for db in (x.store.DATABASE, x.history.LEDGER):
        compact(study / db, target / db)
    with x.history.db(target / x.history.LEDGER) as db:
        require(
            not db.execute("SELECT 1 FROM extension_scopes WHERE opened=1").fetchone()
            and not db.execute(
                "SELECT 1 FROM paid_requests WHERE status IN ('in_flight','received')"
            ).fetchone(),
            "Drain outstanding scopes and requests before sealing",
        )
    for root, dest, patterns in (
        (study, target, ROOT_FILES + EXTENSION_FILES),
        (child, secondary, ("events.jsonl",) + REPEAT_FILES),
    ):
        for relative in sorted(selected(root, patterns)):
            copy(root / relative, dest / relative)
    copy(study / "combined-panel.csv", target / "combined-panel.csv")
    copy(child / "paired-files.csv", secondary / "paired-files.csv")
    for root in (target, secondary):
        require((root / "events.jsonl").is_file(), "Missing event journal")
    planned, repeats = linked_receipts(target)
    available = selected(study, ("arms/*/*/*/receipts/*.json",))
    require(available <= planned, "Unknown primary receipt")
    for path in sorted(available):
        copy(study / path, target / path)
    for path in sorted(repeats):
        copy(child / path, secondary / path)
        attempts = path.parent.parent / "attempts" / path.stem
        for relative in selected(child, (attempts.as_posix() + "/*.json",)):
            copy(child / relative, secondary / relative)
    remote = predictions(
        study / "advisor/remote.sqlite3", target / "advisor/predictions.jsonl"
    )
    for src in (
        x.FROZEN,
        x.CONFIG,
        x.ROUTES,
        *(
            (x.ROOT / "configs/variant_a_glm_route.json",)
            if (study / "extension/glm-transition.json").exists()
            else ()
        ),
        x.DATA / "manifest.json",
        x.DATA / "original/cases.jsonl",
        x.DATA / "annotated/outcomes.jsonl",
    ):
        copy(src, folder / src.relative_to(x.ROOT))
    for name in ("design.json", "registry.json", "runtime.json", "quotes.json"):
        require(
            (target / "extension" / name).is_file(), "Missing extension configuration"
        )
    for root in (target, secondary):
        validate_artifacts(root)
    analysis = target / "extension/analysis"
    saved = x.journal.read_json(analysis / "extension-report.json")
    actual = report.build(target)
    require(
        saved == json.loads(json.dumps(actual))
        and (analysis / "extension-report.md").read_text() == report.render(actual),
        "Stale analysis. Rebuild the report after draining",
    )
    require(
        actual["closed"] or allow_partial, "Incomplete panel requires --allow-partial"
    )
    require(actual["billing"]["activated"], "The primary ledger has not been promoted")
    require(
        len(available) == actual["observed"] or allow_partial,
        "Unindexed primary receipts",
    )
    return {
        "study": target.relative_to(folder).as_posix(),
        "closed": actual["closed"],
        "observed": actual["observed"],
        "planned": actual["planned"],
        "linked_repeats": len(repeats),
        "historical_predictions": remote,
        "prediction_evidence": check_predictions(target),
        "notes": "Private research records. The primary billing database includes repeats. Historical advisor predictions are exported as JSONL. Use the matching project code for offline reanalysis.",
    }


def zip_member(name):
    """Force private regular-file permissions on every ZIP entry."""
    info = zipfile.ZipInfo(safe_name(name).as_posix())
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def pack(folder, archive, metadata):
    """Stream the verified staging tree into ZIP64 with an internal SHA-256 manifest."""
    files = {}
    with zipfile.ZipFile(archive, "x", allowZip64=True) as z:
        for path in sorted(folder.rglob("*")):
            require(not path.is_symlink(), "Symlink in staging tree")
            if path.is_dir():
                continue
            name = path.relative_to(folder).as_posix()
            require(name != MANIFEST, "Reserved member name")
            with (
                reader(path) as src,
                z.open(zip_member(name), "w", force_zip64=True) as dst,
            ):
                files[name] = transfer(src, dst)
        z.writestr(
            zip_member(MANIFEST),
            json.dumps({**metadata, "files": files}, sort_keys=True, indent=2),
        )
    archive.chmod(0o600)


def verify(archive, expected):
    """Check the outer digest, paths and every member's SHA-256 and ZIP CRC by full reads."""
    with reader(archive) as f:
        require(
            HEX.fullmatch(expected) and transfer(f, inspect=False) == expected,
            "Archive SHA-256 mismatch",
        )
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            names = set()
            for info in z.infolist():
                name = safe_name(info.filename).as_posix().casefold()
                require(
                    name not in names and stat.S_ISREG(info.external_attr >> 16),
                    "Duplicate or unsafe ZIP entry",
                )
                names.add(name)
            manifest = json.loads(z.read(MANIFEST))
            files = manifest.pop("files")
            require(
                MANIFEST not in files and set(z.namelist()) == set(files) | {MANIFEST},
                "Incomplete file inventory",
            )
            for name, digest in files.items():
                with z.open(name) as src:
                    require(transfer(src) == digest, "Member SHA-256 mismatch")
    return {**manifest, "files": len(files), "sha256": expected}


def sidecar(path):
    """Follow the project's standalone digest convention."""
    return path.with_suffix(".sha256")


def seal(study, archive, *, allow_partial=False):
    """Build privately and publish without overwriting earlier archives or checksums."""
    study, archive = local(study), local(archive)
    require(archive.suffix == ".zip", "Choose a .zip destination")
    checksum = local(sidecar(archive))
    require(not archive.exists() and not checksum.exists(), "Choose a new archive name")
    archive.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with idle(study), tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        folder = Path(tmp) / "payload"
        metadata = stage(study, folder, allow_partial=allow_partial)
        output = Path(tmp) / "sealed.zip"
        pack(folder, output, metadata)
        digest = x.history.sha(output)
        result = verify(output, digest)
        check = Path(tmp) / "sealed.sha256"
        check.write_text(digest + "\n")
        check.chmod(0o600)
        for file in (output, check):
            with file.open("rb") as f:
                os.fsync(f.fileno())
        os.link(output, archive)
        try:
            os.link(check, checksum)
        except OSError:
            archive.unlink()
            raise
        x.journal.sync_directory(archive.parent)
        return result


def main():
    """Create a private archive or verify an existing one without extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--study", type=Path, default=x.STUDY)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with reader(sidecar(args.verify)) as f:
            digest = f.read(128).decode("ascii").strip()
        result = verify(args.verify, digest)
    else:
        result = seal(args.study, args.output, allow_partial=args.allow_partial)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
