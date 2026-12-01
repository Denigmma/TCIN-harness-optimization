"""Bundle the cold GPU preflight with the five original private training outputs."""

from prepare_kaggle import ROOT, save
from prepare_trained_harness_smoke import build

JOB = "tcin-workbench-cuda-preflight"
NOTEBOOK = "notebooks/workbench-cuda-preflight.ipynb"


def package():
    """Publish source inputs and register each required Kaggle mount."""
    import json

    paths = [
        "scripts/workbench_host.py",
        "scripts/fetch_backbones.py",
        "configs/study-v2.json",
        "data/workbench-v2/manifest.json",
        "data/workbench-v2/original/cases.jsonl",
        "data/workbench-v2/annotated/outcomes.jsonl",
        "testing/bench/results/trained-summary.json",
        "testing/bench/manifests/openrouter-20261201.json",
        "testing/bench/plan_v2.py",
        "testing/bench/run_v2.py",
        "testing/bench/v2_grader.py",
        "testing/bench/study_outcomes.py",
        "pyproject.toml",
        "README.md",
        "LICENSE",
    ]
    stage = build(
        job=JOB, notebook=NOTEBOOK, title="TCIN Workbench CUDA Preflight", extra=paths
    )
    path = stage / "kernel-metadata.json"
    meta = json.loads(path.read_text())
    meta["enable_gpu"] = True
    models = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_text()
    )
    chosen = {
        "harrier-0.6b/full",
        "harrier-270m/matched_reference",
        "harrier-270m/without_strategy",
        "qwen3-4b/full",
        "qwen3-8b/full",
    }
    meta["kernel_sources"] = [
        r["kernel"].rsplit("/", 1)[0]
        for r in models
        if f"{r['encoder']}/{r['variant']}" in chosen
    ]
    assert len(meta["kernel_sources"]) == len(chosen)
    save(path, meta)
    return stage


if __name__ == "__main__":
    print(package())
