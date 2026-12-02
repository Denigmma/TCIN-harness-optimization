"""Check the frozen confirmation panel, restoration and retrospective prefix boundaries."""

import gzip
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"
ROOT = DATA / "confirmation-v1"
RAW_SHA = "bacbc34f101929d13802fd3f1361449bb1451b38c1b45f20f2fb22405861c899"


def source_module(name):
    """Import project extraction code without executing original API definitions."""
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen():
    """Unpack the portable evaluation payload in memory."""
    return [
        json.loads(line)
        for line in gzip.decompress(
            (ROOT / "frozen.jsonl.gz").read_bytes()
        ).splitlines()
    ]


def test_frozen_bytes_and_disjoint_strata(tmp_path):
    """A fresh checkout restores by hash and call/no-call groups never share a dialogue."""
    restore = source_module("restore")
    destination = tmp_path / "eval/data.jsonl"
    assert restore.restore(destination) == RAW_SHA
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == RAW_SHA
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    all_rows = frozen()
    assert [r["id"] for r in all_rows] == manifest["ids"]
    assert len({r["context_sha256"] for r in all_rows}) == len(all_rows) == 140
    assert len({r["opener_sha256"] for r in all_rows}) == 122
    used = set()
    for r in all_rows:
        names = {t["name"] for t in r["tools"]}
        assert set(r["positive_tools"]) <= names
        assert hashlib.sha256(r["context"].encode()).hexdigest() == r["context_sha256"]
        encoded = json.dumps(
            r["tools"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
        assert hashlib.sha256(encoded).hexdigest() == r["catalogue_sha256"]
        if r["source"] == "toolace":
            normalized = {
                "".join(s for s in n.casefold() if s.isalnum()) for n in names
            }
            assert not normalized & used
            used.update(normalized)
    assert len(used) == 202
    for source, counts in [("api-bank-l3", (48, 20)), ("toolace", (48, 24))]:
        panel = [r for r in all_rows if r["source"] == source]
        strata = [
            [r for r in panel if bool(r["positive_tools"]) == positive]
            for positive in (True, False)
        ]
        assert tuple(map(len, strata)) == counts
        assert not {r["dialogue_id"] for r in strata[0]} & {
            r["dialogue_id"] for r in strata[1]
        }


def test_archived_observations_and_targets():
    """Compare every exported model input and next-call label with the original event sequence."""
    l3 = ROOT / "original/api-bank-level-3.json"
    ace = DATA / "toolace-transfer/original/data.json"
    if not l3.is_file() or not ace.is_file():
        pytest.skip("Optional raw release files have not been restored")
    prep = source_module("prepare")
    api = json.loads(l3.read_bytes())
    ace_rows = json.loads(ace.read_bytes())
    privacy = Counter()
    for r in frozen():
        i = r["event_index"]
        if r["source"] == "api-bank-l3":
            d = api[r["source_index"]]
            assert d["apis"][i]["api_name"] != "ToolSearcher"
            prefix = [{"role": "User", "text": d["requirement"].strip()}]
            for op in d["apis"][: i + 1]:
                if op["api_name"] != "ToolSearcher":
                    prefix.append(
                        {
                            "role": "API",
                            "api_name": op["api_name"],
                            "param_dict": op["input"],
                            "result": op["output"],
                        }
                    )
            assert prep.API.context(prefix) == r["context"]
            later = [
                e["api_name"]
                for e in d["apis"][i + 1 :]
                if e["api_name"] != "ToolSearcher"
            ]
            assert r["positive_tools"] == later[:1]
            assert "Tool ToolSearcher" not in r["context"]
            for e in d["apis"][: i + 1]:
                for k, v in e["input"].items():
                    if k.lower() == "password" and v:
                        assert not re.search(
                            r"(?<!\w)" + re.escape(v) + r"(?!\w)", r["context"]
                        )
                        privacy[r["id"]] += 1
        else:
            d = ace_rows[r["source_index"]]
            events = d["conversations"]
            assert events[i]["from"] == "tool"
            assert (
                "\n".join(
                    prep.ACE.ROLES[e["from"]] + ": " + e["value"]
                    for e in events[: i + 1]
                )
                == r["context"]
            )
            assert prep.ACE.schemas(d["system"]) == r["tools"]
            assert (
                prep.ACE.next_targets(events, i, [t["name"] for t in r["tools"]])
                == r["positive_tools"]
            )
    assert len(privacy) == 5
