"""Bridge pilot configurations to real harness and checkpoint inference APIs."""

import gc
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
ISSUES = {
    "context": "Упустил мой контекст",
    "facts": "Ошибка в фактах",
    "search": "Не собрал данные",
    "document": "Не учёл вложение",
    "verify": "Не проверил результат",
    "loop": "Повторил действие",
    "incomplete": "Не довёл до результата",
    "clarity": "Непонятное объяснение",
}


def demo_advisor(record):
    """Return a constant control signal solely for exercising the local UI."""
    return {
        "feedback": "Inspect the evidence from the previous tool before continuing."
    }


class Runtime:
    """Discover trained models and call the shared harness for one branch."""

    def __init__(self):
        self.checkpoints = Path(os.getenv("TCIN_CHECKPOINT_ROOT", ROOT / "outputs"))
        self._lock = Lock()
        self._variant = None
        self._advisor = None

    def catalog(self):
        """List only live-capable choices or clearly marked offline controls."""
        from tcin_harness import catalog

        config = catalog()
        live = os.getenv("TCIN_ENABLE_LIVE") == "1" and bool(
            os.getenv("OPENROUTER_API_KEY")
        )
        config = {
            **config,
            "harnesses": [
                h
                for h in config["harnesses"]
                if not h.get("optional_package") or find_spec(h["optional_package"])
            ],
            "actors": [
                row
                for row in config["actors"]
                if live or row["id"] == "offline-scripted"
            ],
        }
        advisors = [{"id": "demo", "label": "Демо · шаблонный совет"}]
        if self.checkpoints.is_dir():
            for manifest in sorted(self.checkpoints.rglob("model.json")):
                folder = manifest.parent
                if all(
                    (folder / name).is_file()
                    for name in (
                        "heads.safetensors",
                        "adapter/adapter_config.json",
                        "adapter/adapter_model.safetensors",
                    )
                ):
                    relative = folder.relative_to(self.checkpoints)
                    try:
                        encoder = json.loads(manifest.read_text())["encoder"]
                        model = encoder["model_id"].split("/")[-1]
                        variant = encoder["variant"]
                    except (OSError, ValueError, TypeError, KeyError):
                        continue
                    version = next(
                        (
                            part
                            for part in relative.parts
                            if part.startswith("v") and part[1:].isdigit()
                        ),
                        "",
                    )
                    label = " · ".join(
                        part for part in (model, variant, version) if part
                    )
                    advisors.append({"id": relative.as_posix(), "label": label})
        config.update(advisors=advisors, issues=ISSUES)
        return config

    def _load(self, variant):
        from tcin_model import load_advisor

        if self._variant != variant:
            if self._advisor is not None:
                self._advisor = None
                self._variant = None
                gc.collect()
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._advisor = load_advisor(self.checkpoints / variant)
            self._variant = variant
        return self._advisor

    def run(self, *, advisor, **kwargs):
        """Generate a reply with an isolated arm history and environment state."""
        from tcin_harness import run_turn

        predictor = None
        if advisor == "demo":
            predictor = demo_advisor
        elif advisor:

            def predict(record):
                with self._lock:
                    return self._load(advisor)(record)

            predictor = predict
        return run_turn(advisor=predictor, **kwargs)
