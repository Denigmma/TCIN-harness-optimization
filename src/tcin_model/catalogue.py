"""Optional retrieval policy for wholly unseen tool catalogues."""

import hashlib
import json
from pathlib import Path

import torch

from .data import describe_tools
from .encoder import QUERY
from .predict import Predictor

CONFIG = Path(__file__).resolve().parents[2] / "configs/catalogue-retrieval.json"


def schema_digest(text):
    """Fingerprint the same canonical schema string consumed by the encoder."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CatalogueAdvisor:
    """Route known catalogues to TCIN and new catalogues to frozen dense retrieval."""

    def __init__(self, predictor, config):
        spec = predictor.model.spec
        keys = ("model_id", "revision", "context_tokens", "tool_tokens")
        if any(config[k] != spec[k] for k in keys):
            raise ValueError(
                "Catalogue retrieval calibration belongs to a different encoder"
            )
        self.predictor = predictor
        self.known = frozenset(config["training_schema_sha256"])
        self.threshold = config["no_tool_threshold"]
        if not self.known or not -1 <= self.threshold <= 1:
            raise ValueError("Invalid training catalogue or validation threshold")

    @classmethod
    def from_checkpoint(cls, path, *, device=None, config_path=CONFIG):
        """Load one copy of the calibrated base and the original trained TCIN."""
        config = json.loads(Path(config_path).read_text())
        return cls(Predictor.from_checkpoint(path, device=device), config)

    def __call__(self, record):
        """Produce soft advice and expose candidate ranks independently of abstention."""
        names, texts = describe_tools(record)
        if any(schema_digest(text) in self.known for text in texts):
            return {**self.predictor.predict(record), "catalogue_route": "trained"}
        scores = {}
        if texts:
            model = self.predictor.model
            with self.predictor.lock, torch.inference_mode():
                vectors = model.tool_vectors(texts)
                with model.backbone.disable_adapter():
                    context = model.embed(
                        [QUERY + record["context"]], model.spec["context_tokens"]
                    )
                scores = dict(
                    zip(names[:-1], (vectors @ context[0]).tolist(), strict=True)
                )
        ranked = sorted(scores, key=lambda name: (-scores[name], name))
        top = ranked[0] if ranked else None
        send = top is not None and scores[top] >= self.threshold
        return {
            "catalogue_route": "frozen-retrieval",
            "ranked_candidates": ranked,
            "cosines": scores,
            "tool": top if send else "NO_TOOL",
            "candidate": top,
            "intervene": send,
            "estimated_effect": None,
            "feedback": f"Suggested tool: {top}. Use your own judgment."
            if send
            else "",
        }
