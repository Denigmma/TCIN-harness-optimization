"""Verify that catalogue routing preserves known behavior and keeps abstention explicit."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from tcin_model.catalogue import CatalogueAdvisor, schema_digest
from tcin_model.data import describe_tools


class StubEncoder:
    """Provide two normalized directions and track the adapter's state."""

    def __init__(self):
        self.spec = {
            "model_id": "unit",
            "revision": "1",
            "context_tokens": 24,
            "tool_tokens": 12,
        }
        self.backbone = self
        self.disabled = False
        self.calls = 0

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def tool_vectors(self, texts):
        return torch.tensor(
            [[1.0, 0.0] if t.startswith("read") else [0.0, 1.0] for t in texts]
        )

    def embed(self, texts, limit):
        assert self.disabled and limit == self.spec["context_tokens"]
        self.calls += 1
        return torch.tensor([[1.0, 0.0]])


def record(*names):
    return {
        "context": "Review the result",
        "tools": [{"name": n, "description": "test"} for n in names],
    }


def test_frozen_route_ranking_threshold_and_known_mixed_catalogue():
    model = StubEncoder()
    known_text = describe_tools(record("known"))[1][0]
    config = {
        **model.spec,
        "training_schema_sha256": [schema_digest(known_text)],
        "no_tool_threshold": 0.8,
    }
    original = {"tool": "known", "feedback": "existing"}
    advisor = CatalogueAdvisor(
        SimpleNamespace(model=model, lock=threading.Lock(), predict=lambda _: original),
        config,
    )
    assert advisor(record("read_x", "known")) == {
        **original,
        "catalogue_route": "trained",
    }
    assert model.calls == 0
    suggested = advisor(record("update", "read_x"))
    assert (
        suggested["ranked_candidates"] == ["read_x", "update"]
        and suggested["intervene"]
    )
    assert suggested["estimated_effect"] is None and not model.disabled
    weak = advisor(record("update"))
    assert (
        weak["candidate"] == "update"
        and weak["tool"] == "NO_TOOL"
        and weak["feedback"] == ""
    )
    empty = advisor(record())
    assert (
        empty["candidate"] is None
        and empty["ranked_candidates"] == []
        and not empty["intervene"]
    )
    assert model.calls == 2
