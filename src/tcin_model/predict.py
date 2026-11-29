"""Portable TCIN inference from a manifest, safe tensors and a PEFT adapter."""

import json
from pathlib import Path
from threading import Lock

import torch
from safetensors.torch import load_file

from .data import ASPECTS, STRATEGIES
from .decision import decision
from .encoder import EncoderModel


class Predictor:
    """A checkpoint-bound, thread-safe advisor with calibrated preferences."""

    def __init__(self, model, temperatures):
        self.model = model
        self.temperatures = temperatures
        self.lock = Lock()

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device=None):
        """Restore the exact backbone revision and the trained TCIN components."""
        path = Path(checkpoint)
        metadata = json.loads((path / "model.json").read_text())
        if metadata["format"] != 1:
            raise ValueError("Unsupported TCIN checkpoint format")
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        model = EncoderModel(metadata["encoder"], device=device, checkpoint=path)
        model.heads.load_state_dict(load_file(str(path / "heads.safetensors")))
        return cls(model, metadata["temperatures"])

    def predict(self, record):
        """Return scores and the exact nonbinding message injected into the actor."""
        with self.lock, torch.inference_mode():
            outputs, names = self.model.forward(record)
            return format_scores(
                outputs,
                names,
                self.temperatures,
                self.model.spec.get("effect_supervised", False),
            )


def format_scores(outputs, names, temperatures, trained_gate):
    """Convert logits into the same decision during evaluation and deployment."""
    critic, policy, choice, effects = outputs
    aspects = dict(zip(ASPECTS, critic.sigmoid().tolist()))
    strategies = dict(
        zip(
            STRATEGIES,
            (policy / temperatures["strategy"]).softmax(0).tolist(),
        )
    )
    rows = (choice / temperatures["tools"]).softmax(1).tolist()
    tools = {c: dict(zip(names, row)) for c, row in zip(STRATEGIES, rows)}
    effects_by_arm = None
    if trained_gate:
        effects_by_arm = {
            c: dict(zip(names, row)) for c, row in zip(STRATEGIES, effects.tolist())
        }
    return decision(aspects, strategies, tools, effects_by_arm)
