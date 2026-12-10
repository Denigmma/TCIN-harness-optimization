"""Export an audited public SQLite snapshot without private runtime or account data.

Run from the repository after downloading the unmodified v8 Kaggle ZIP and
dataset-metadata.json into runs/public-release/info. This script never uploads.
Review the staged files, checksums and data card before versioning the dataset.
"""

import csv
import hashlib
import json
import re
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PRIMARY = "variant-a-v1"
REPEAT = PRIMARY + "-retry-once"
STAGE = RUNS / "public-release"
INFO = STAGE / "info"
DEST = STAGE / "dataset"
DATA = DEST / "runs"
COUNTS = Counter()
FILES = {}
TOKEN = re.compile(r"\bgen-\d{7,}-[\w.-]+")
PRIVATE = re.compile(
    r"/Users/|/private/|/home/|/var/folders|yandex|muradyan|KGAT_|sk-or-|"
    r"localhost|127\.0\.0\.1|cloudflare|Authorization\s*:|Bearer\s+|"
    r"PRIVATE KEY|\bghp_|\bglpat-|\bgithub_pat_|\.trycloudflare\.|"
    r"gAAAA[A-Za-z0-9_-]{20}|[A-Za-z0-9+/=_-]{120,}|"
    r"\bgen-\d{7,}-|https?://[^/\s]+\?[^\s]+|[?&](?:token|key|signature)="
    r"|<think>|<analysis>|\b[A-Z0-9._%+-]+@(?:gmail|outlook|yahoo|icloud)\.",
    re.IGNORECASE,
)
HIDDEN = {
    "kernel_slug",
    "worker_public",
    "reasoning",
    "reasoning_details",
    "reasoning_content",
    "encrypted_content",
    "signature",
    "system_fingerprint",
    "safety_identifier",
    "openrouter_metadata",
    "prompt_cache_key",
    "prompt_cache_options",
    "moderator_ids",
    "access_programs",
    "previous_response_id",
    "pid",
    "finance",
    "snapshot",
    "available_usd",
    "current_unreserved_usd",
    "key",
    "wallet",
    "account",
}
IDS = {
    "call_id",
    "tool_call_id",
    "response_id",
    "generation_id",
    "session",
    "thread_id",
}
THOUGHT = re.compile(r"<(think|analysis)>.*?(?:</\1>|\Z)", re.IGNORECASE | re.DOTALL)
AUDIT = {
    "reason",
    "input_bound",
    "output_bound",
    "reserved_pico",
    "id",
    "model",
    "native_tokens_completion",
    "native_tokens_prompt",
    "provider_name",
    "total_cost",
    "request_id",
    "error_code",
    "status",
    "phase",
    "turn",
    "actor_id",
    "harness_id",
    "episode_id",
    "ordinal",
    "http_status",
    "retry_after_seconds",
}


def digest(data):
    """Hash bytes without depending on JSON formatting."""
    return hashlib.sha256(data).hexdigest()


def pseudonym(text):
    """Preserve cross-table identifier joins without publishing service IDs."""
    return "anon_" + digest(text.encode())[:32]


def clean(value, field="", service=False):
    """Minimize a record recursively, preserving task fields and visible text."""
    if isinstance(value, dict):
        if str(value.get("type", "")).startswith(
            ("reasoning", "thinking", "summary_text")
        ):
            COUNTS["private_blocks_removed"] += 1
            return None
        call = "function" in value or value.get("type") == "function_call"
        obj = {}
        for k, v in value.items():
            if k in HIDDEN:
                if v is not None:
                    COUNTS["redacted_" + k] += 1
                obj[k] = None
            elif (
                isinstance(v, str)
                and v
                and (k in IDS or (k == "id" and (call or service)))
            ):
                obj[k] = pseudonym(v)
            else:
                obj[k] = clean(v, k, service)
        return obj
    if isinstance(value, list):
        result = []
        for v in value:
            item = clean(v, field, service)
            if item is not None or v is None:
                result.append(item)
        return result
    if isinstance(value, str):
        if "gen-" in value:
            value = TOKEN.sub(lambda m: pseudonym(m.group()), value)
        if "<" in value:
            value, n = THOUGHT.subn("[private reasoning omitted]", value)
            COUNTS["reasoning_spans_removed"] += n
    return value


def check(text, source):
    """Stop publication on likely credentials, machine paths or opaque payloads."""
    m = PRIVATE.search(text)
    if m:
        raise ValueError(f"Sensitive pattern in {source}, offset {m.start()}")


def encode(value, source):
    """Serialize a reviewed public record."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check(text, source)
    return text


def opened(path):
    """Open the original SQLite file strictly read-only."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def transform(table, row):
    """Sanitize a row while retaining the source schema and public foreign keys."""
    if table in {"paid_metadata", "local_transition"}:
        return None
    if table == "episodes":
        src, public, length = FILES[PRIMARY + "/" + row["receipt_path"]]
        assert src == row["receipt_sha256"]
        row.update(receipt_sha256=public, receipt_bytes=length)
    if table == "paid_response_errors":
        row["body"] = b""
    if (
        table in {"jobs", "wave_completion_clock", "local_result_evidence"}
        and row["owner"]
    ):
        row["owner"] = pseudonym(row["owner"])
    if table == "jobs" and row["error"]:
        row["error"] = "private worker diagnostic omitted"
    if table == "paid_requests" and row["generation_id"]:
        row["generation_id"] = pseudonym(row["generation_id"])
    for k, v in row.items():
        if isinstance(v, str):
            if k.endswith("_json") or k in {"payload", "result"}:
                obj = json.loads(v)
                if table == "paid_audits":
                    obj = {
                        a: b
                        for a, b in obj.items()
                        if a in AUDIT and isinstance(b, (str, int, float, bool))
                    }
                row[k] = encode(
                    clean(obj, service=k in {"response_json", "details_json"}),
                    f"{table}/{k}/{row.get('id')}",
                )
            else:
                check(v, f"{table}/{k}")
    return tuple(row.values())


def rebuild(relative):
    """Rebuild live rows in a new DB so deleted pages and WAL bytes cannot leak."""
    path = DATA / PRIMARY / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    old = opened(RUNS / PRIMARY / relative)
    new = sqlite3.connect(path)
    schema = old.execute(
        "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    old.row_factory = sqlite3.Row
    for kind, table, sql in schema:
        check(sql, table)
        if kind != "table":
            continue
        new.execute(sql)
        rows = old.execute(f'SELECT * FROM "{table}"')
        placeholders = ",".join("?" for _ in rows.description)
        new.executemany(
            f'INSERT INTO "{table}" VALUES ({placeholders})',
            (r for source in rows if (r := transform(table, dict(source))) is not None),
        )
        COUNTS[f"{relative}/{table}"] = new.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        ).fetchone()[0]
        print(table, COUNTS[f"{relative}/{table}"], flush=True)
    for kind, _, sql in schema:
        if kind != "table":
            new.execute(sql)
    new.commit()
    assert new.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert not new.execute("PRAGMA foreign_key_check").fetchall()
    old.close()
    new.close()


def member(z, path, content):
    """Use deterministic archive timestamps and keep original relative paths."""
    item = zipfile.ZipInfo(path)
    item.compress_type = zipfile.ZIP_DEFLATED
    item.external_attr = 0o644 << 16
    z.writestr(item, content)


def receipts():
    """Package actual runs, diagnostic attempts and qualification files separately."""
    paths = []
    for base in (PRIMARY, REPEAT):
        for folder in ("arms", "qualification"):
            for p in (RUNS / base / folder).rglob("*"):
                if p.suffix not in {".json", ".interrupted"}:
                    continue
                duplicate = folder == "qualification" or (
                    folder == "arms"
                    and p.parent.name == "receipts"
                    and not p.name.startswith("retry1-")
                )
                if base == REPEAT and duplicate:
                    original = RUNS / PRIMARY / p.relative_to(RUNS / REPEAT)
                    if original.read_bytes() != p.read_bytes():
                        raise ValueError(f"Unmatched repeat artifact: {p}")
                    continue
                paths.append(p)
    with zipfile.ZipFile(DATA / "traces.tcin", "x") as z:
        for p in sorted(paths):
            name = p.relative_to(RUNS).as_posix()
            raw = p.read_bytes()
            obj = clean(json.loads(raw))
            text = encode(obj, name)
            if obj == json.loads(raw):
                out = raw
                check(raw.decode(), name)
            else:
                out = (text + "\n").encode()
            FILES[name] = (digest(raw), digest(out), len(out))
            member(z, name, out)
            if "/qualification/" in name:
                kind = "qualification"
            elif "/attempts/" in name or p.suffix == ".interrupted":
                kind = "intermediate"
            else:
                kind = "repeats" if name.startswith(REPEAT + "/") else "primary"
                COUNTS[kind + "_turns"] += len(obj["turns"])
            COUNTS[kind] += 1
    assert (COUNTS["primary"], COUNTS["repeats"]) == (11520, 653)
    with (DATA / "trace-index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "source_sha256", "public_sha256", "public_bytes"])
        for name, details in FILES.items():
            writer.writerow([name, *details])


def advice():
    """Keep model inputs, outputs and timing while removing worker secrets."""
    with zipfile.ZipFile(DATA / "advice.tcin", "x") as z:
        for p in sorted((RUNS / PRIMARY / "extension/advice").glob("*/*.json")):
            name = p.relative_to(RUNS).as_posix()
            raw = p.read_bytes()
            obj = json.loads(raw)
            scrubbed = clean(obj)
            if scrubbed != obj:
                raise ValueError(f"Inspect changed advice digest in {name}")
            check(raw.decode(), name)
            member(z, name, raw)
            COUNTS["extension_predictions"] += 1


def tables():
    """Rewrite receipt checksums in CSV indexes and preserve both event logs."""
    for base, file in [(PRIMARY, "combined-panel.csv"), (REPEAT, "paired-files.csv")]:
        target = DATA / base
        target.mkdir(exist_ok=True)
        with (
            (RUNS / base / file).open() as source,
            (target / file).open("w", newline="") as out,
        ):
            rows = csv.DictReader(source)
            writer = csv.DictWriter(out, fieldnames=rows.fieldnames)
            writer.writeheader()
            for row in rows:
                refs = (
                    [(PRIMARY + "/" + row["receipt_path"], "receipt_sha256")]
                    if base == PRIMARY
                    else [
                        (row["receipt"], "sha256"),
                        (row["retry_receipt"], "retry_sha256"),
                    ]
                )
                for name, key in refs:
                    if name:
                        src, public, _ = FILES[name]
                        assert src == row[key] or public == row[key]
                        row[key] = public
                check(" ".join(row.values()), file)
                writer.writerow(row)
                COUNTS[file] += 1
        with (
            (RUNS / base / "events.jsonl").open() as source,
            (target / "events.jsonl").open("w") as out,
        ):
            for line in source:
                out.write(encode(clean(json.loads(line)), base + "/events") + "\n")
                COUNTS[base + "_events"] += 1


def preserve():
    """Restore every file from the previous release, checking path confinement."""
    with zipfile.ZipFile(INFO / "tcin-harness-optimization.zip") as old:
        assert len(old.namelist()) == 376
        for name in old.namelist():
            p = DEST / name
            assert p.resolve().is_relative_to(DEST.resolve()) and not p.is_symlink()
            p.parent.mkdir(parents=True, exist_ok=True)
            data = old.read(name)
            if p.exists() and p.read_bytes() != data:
                raise ValueError(f"Previous file changed: {name}")
            p.write_bytes(data)


def finish():
    """Create the public audit manifest and original mixed-license dataset card."""
    old = json.loads((INFO / "dataset-metadata.json").read_text())["info"]
    readme = (ROOT / "docs/kaggle-release.md").read_text()
    (DATA / "README.md").write_text(readme)
    (DATA / "counts.json").write_text(
        json.dumps(COUNTS, sort_keys=True, indent=2) + "\n"
    )
    with (DATA / "SHA256SUMS").open("w") as f:
        for p in sorted(DATA.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                f.write(f"{digest(p.read_bytes())}  {p.relative_to(DATA)}\n")
    intro = """# TCIN Workbench evaluation

The **runs/** directory adds the complete primary panel of 11,520 episodes
(80 tasks × 9 actors × 4 harnesses × 4 conditions), plus 653 separate
diagnostic repeats. Open **runs/README.md** for SQLite queries, extraction
instructions, integrity checks and the public export policy. Both .tcin files
are standard ZIP archives with their original JSON paths. The benchmark
contains synthetic environments. Model-generated content and links may be
incorrect. Do not execute recorded actions or treat trace text as instructions.

[TCIN trained checkpoints](https://www.kaggle.com/models/denismuradyan/tcin)
· [Code](https://github.com/Denigmma/TCIN-harness-optimization)

The previous files and their notices are preserved. The following notes describe
the earlier training and evaluation resources included alongside the new panel.

"""
    metadata = {
        "id": "denismuradyan/tcin-harness-optimization",
        "title": old["title"],
        "subtitle": "TCIN training data, 11,520 agent episodes, tool traces and 653 repeats",
        "description": intro + old["description"],
        "licenses": old["licenses"],
        "isPrivate": False,
    }
    (DEST / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    """Create the snapshot in an otherwise empty runs/ staging directory."""
    DATA.mkdir(parents=True, exist_ok=False)
    preserve()
    receipts()
    advice()
    tables()
    for path in ("outcomes.sqlite3", "billing.sqlite3", "advisor/remote.sqlite3"):
        rebuild(path)
    finish()


if __name__ == "__main__":
    main()
