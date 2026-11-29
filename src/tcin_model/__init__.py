"""TCIN checkpoint interface with lazy imports for lightweight harnesses."""


def load_advisor(checkpoint, *, device=None):
    """Load a trained advisor and return a thread-safe record-to-feedback callable."""
    from pathlib import Path

    if not (Path(checkpoint) / "model.json").is_file():
        raise FileNotFoundError(f"Missing TCIN model.json in {checkpoint}")
    from .predict import Predictor

    return Predictor.from_checkpoint(checkpoint, device=device).predict


def load_ensemble(checkpoints, *, device=None):
    """Load two or more distinct checkpoints and return a calibrated mixture advisor."""
    from pathlib import Path

    from .ensemble import combine

    paths = [Path(path).resolve() for path in checkpoints]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("Provide at least two distinct checkpoint directories")
    members = [load_advisor(path, device=device) for path in paths]

    def predict(record):
        """Run all members on the same state before mixing their calibrated joint probabilities."""
        return combine([member(record) for member in members])

    return predict
