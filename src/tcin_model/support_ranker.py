"""An opt-in Qwen 8B ranker that uses semantic retrieval beyond its training catalogues."""

import hashlib
from pathlib import Path

from .catalogue import frozen_cosines
from .data import NO_TOOL, describe_tools
from .decision import render_feedback
from .predict import Predictor

# The released training panel contains 192 six-tool and 1,512 fourteen-tool states.
TRAIN_MAX_TOOLS = 14
WEIGHT_HASHES = {
    "model.json": "51b289bd261714ef27747207d416507ee195d98042b0bb526c979aae00829660",
    "heads.safetensors": "3f99e475f1fda72decd8e13e73369018643903682013cfa226e51a0eabf0707e",
    "adapter/adapter_config.json": "84f603307ac0b7db608c3cabf6459f8c5db8fdd08a2ba5d77b2f60ffce9d3c85",
    "adapter/adapter_model.safetensors": "0bdfa0519b8587e2a7120773cd6d88228e763cc144860dead472d071eb1cd3ee",
}


def verify_support_checkpoint(checkpoint):
    """Reject weights or calibration outside the evaluated checkpoint contract."""
    for name, expected in WEIGHT_HASHES.items():
        path = Path(checkpoint) / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"Support ranker requires the released full Qwen 8B checkpoint: {name}"
            )


def marginal_ranking(prediction):
    """Order real tools by their trained marginal probability, breaking ties by name."""
    tools = prediction["tools"]
    probabilities = {
        name: sum(
            weight * tools[s][name] for s, weight in prediction["strategies"].items()
        )
        for name in tools[prediction["strategy"]]
        if name != NO_TOOL
    }
    return sorted(probabilities, key=lambda n: (-probabilities[n], n))


class SupportRanker:
    """Choose a retrieval order using only the actual number of available real tools."""

    def __init__(self, predictor):
        self.predictor = predictor

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device=None):
        """Load the original calibrated heads and a single copy of the backbone."""
        verify_support_checkpoint(checkpoint)
        return cls(Predictor.from_checkpoint(checkpoint, device=device))

    def predict(self, record):
        """Produce deployable advice, using the extra frozen pass only on large catalogues."""
        prediction, _ = self.inspect(record, include_cosine=False)
        return prediction

    def inspect(self, record, *, include_cosine=True):
        """Also compute the raw-cosine comparator when collecting offline measurements."""
        names, texts = describe_tools(record)
        native = self.predictor.predict(record)
        learned_order = marginal_ranking(native)
        semantic = len(texts) > TRAIN_MAX_TOOLS
        cosines = None
        if semantic or include_cosine:
            cosines = frozen_cosines(
                self.predictor, record["context"], names[:-1], texts
            )
        order = (
            sorted(cosines, key=lambda n: (-cosines[n], n))
            if semantic
            else learned_order
        )
        result = {
            **native,
            "catalogue_route": "semantic" if semantic else "learned",
            "ranked_candidates": order,
            "native_ranking": learned_order,
            "native_tool": native["tool"],
            "native_intervene": native["intervene"],
            "native_feedback": native["feedback"],
        }
        # Changing a ranking never creates advice on a native abstention or a NO_TOOL decision.
        if (
            semantic
            and native["intervene"]
            and native["tool"] != NO_TOOL
            and order[0] != native["tool"]
        ):
            candidate = order[0]
            strategy = native["strategy"]
            delta = native["conditional_effects"][strategy][candidate]
            result.update(
                tool=candidate,
                estimated_effect=delta,
                intervene=delta > 0,
                feedback=render_feedback(native["aspects"], strategy, candidate)
                if delta > 0
                else "",
            )
        return result, cosines
