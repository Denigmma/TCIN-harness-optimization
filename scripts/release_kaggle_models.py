"""Build allowlisted, standalone Kaggle Models variations from TCIN checkpoints."""

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/public-release/models"
OWNER = "denismuradyan"
SOURCE = "https://github.com/Denigmma/TCIN-harness-optimization"
DATA = f"{OWNER}/tcin-harness-optimization"
TITLE = "TCIN Tool-Conditioned Intervention Network"
OVERVIEW = f"""TCIN is a PyTorch advisor for tool-using language agents. It reads a trajectory
prefix and a variable catalogue of tool schemas after a tool observation. It can
return a short suggestion for the next turn or abstain. The actor keeps control
of its actions. No text generator is bundled.

### Which variation to use

Harrier 270M is the smallest full advisor. Harrier 0.6B, Qwen3 4B and Qwen3 8B
are the three full advisors used in the paired Workbench evaluation. Five
additional Harrier 270M checkpoints support controlled ablations. Use the
matched reference when comparing those ablations. A training ablation and
running the actor without feedback are different experimental conditions.

### Contents

Each variation includes all trained TCIN tensors (LoRA adapter and task heads),
calibration parameters, the decision rule, inference code, a worked example,
a checksum manifest and the exact revision of the upstream encoder. Install
the requirements in a Python environment, then run `python example.py` from
the variation directory. Internet access is needed to fetch the base encoder
once unless a local snapshot is supplied. Frozen third-party bases remain
with their original authors and retain their own licenses.

### Evaluation and limitations

Training and evaluation use proxy supervision and controlled tool environments.
Scores estimate preferences learned in that setting. They are not calibrated
guarantees of a successful future action. Hints can distract an actor even when
the diagnostic head is accurate. Evaluate paired end-to-end outcomes on new
tools and enforce tool permissions separately. Long contexts and schemas are
truncated. The standalone advisor predicts on a supplied record. To reproduce
a harness experiment, use the matching state serializer, feedback policy and
fixtures in the project.

[Source and methods]({SOURCE}) · [Training results]({SOURCE}/blob/main/docs/training-results.md)
· [Data and provenance](https://www.kaggle.com/datasets/{DATA})
"""
EXAMPLE = '''"""Run a local prediction from a downloaded Kaggle variation."""

import json
from pathlib import Path

from tcin_model import load_advisor


def main():
    """Suggest the next step after an unsuccessful test run."""
    advise = load_advisor(Path(__file__).resolve().parent / "checkpoint")
    result = advise(
        {
            "context": "Fix the parser. The tests failed. No traceback was provided.",
            "tools": [
                {
                    "name": "read_log",
                    "description": "Read the most recent test log.",
                    "parameters": {"type": "object", "properties": {}},
                },
                {
                    "name": "run_tests",
                    "description": "Run the parser test suite.",
                    "parameters": {"type": "object", "properties": {}},
                },
            ],
        }
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
'''
REQUIREMENTS = """torch>=2.4
transformers==4.57.6
peft==0.17.1
accelerate>=1.2,<2
safetensors>=0.4
bitsandbytes>=0.46,<0.50; platform_system == 'Linux'
"""
FILES = [
    "model.json",
    "heads.safetensors",
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
]
MODULES = ["__init__", "data", "decision", "encoder", "ensemble", "network", "predict"]


def write(path, data):
    """Write UTF-8 metadata for the official Kaggle CLI."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def digest(path):
    """Compute a stable file checksum."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variation(path, runs):
    """Copy only inference artifacts, never optimizer state or training logs."""
    tier, experiment = path.relative_to(ROOT / "outputs").parts[:2]
    suffix = "" if experiment == "full" else "-" + experiment.replace("_", "-")
    slug = tier.replace(".", "-") + suffix
    dest = OUT / slug
    source = path.parent
    spec = json.loads(path.read_text())["encoder"]
    base = "https://huggingface.co/" + spec["model_id"]
    revision = spec["revision"]
    assert re.fullmatch("[0-9a-f]{40}", revision)
    run = next(link for link in runs if link.split("/")[5] == "tcin-" + slug)
    usage = f"""This variation uses [{spec["model_id"]}]({base}/tree/{revision})
at revision `{revision}` under the upstream {spec["license"]} license.
The included trained components and Python code are MIT licensed.
See the [training notebook]({run}) and [dataset](https://www.kaggle.com/datasets/{DATA}).

Extract all files into the same directory. With Python 3.12, run

```bash
python -m pip install -r requirements.txt
python example.py
```

The loader fetches the pinned base from Hugging Face. For offline use,
set `TCIN_BASE_MODEL_DIR` to that revision's local directory including
the tokenizer. CUDA is selected when available. The reference loader uses
BF16 where supported and FP16 otherwise on CUDA, with NF4 base weights for
the Qwen variations. CPU uses dense FP32 and needs substantial RAM for
larger encoders (over 32 GB for 8B). Different precision can change decisions.

Pass a dictionary with a text `context` and a list of uniquely named
`tools` to the callable returned by `tcin_model.load_advisor("checkpoint")`.
Context and tool descriptions have token limits of {spec["context_tokens"]} and
{spec["tool_tokens"]}, respectively. Keep the latest observation in the
context window. Diagnostic, strategy, tool and feedback outputs are
interpreted by the bundled decision rule. In ablations, omitted objectives
must not be interpreted as trained predictions. Treat the output as advice.
"""
    overview = f"TCIN with {tier}, {experiment.replace('_', ' ')}. "
    overview += (
        "Controlled training comparison on Harrier 270M."
        if suffix
        else "Full multi-head advisor with a trained intervention gate."
    )
    for name in FILES:
        target = dest / "checkpoint" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    (dest / "tcin_model").mkdir(exist_ok=True)
    for module in MODULES:
        name = f"tcin_model/{module}.py"
        shutil.copyfile(ROOT / "src" / name, dest / name)
    shutil.copyfile(ROOT / "LICENSE", dest / "LICENSE")
    (dest / "example.py").write_text(EXAMPLE)
    (dest / "requirements.txt").write_text(REQUIREMENTS)
    (dest / "README.md").write_text(f"# {TITLE}\n\n{overview}\n\n{usage}\n{OVERVIEW}")
    write(
        dest / "model-instance-metadata.json",
        {
            "ownerSlug": OWNER,
            "modelSlug": "tcin",
            "instanceSlug": slug,
            "framework": "PyTorch",
            "overview": overview,
            "usage": usage,
            "licenseName": "MIT",
            "fineTunable": True,
            "trainingData": [DATA],
            "modelInstanceType": "external_variant",
            "externalBaseModelUrl": base,
        },
    )
    members = [
        p
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p.name not in {"SHA256SUMS", "model-instance-metadata.json"}
    ]
    expected = {"checkpoint/" + n for n in FILES} | {
        f"tcin_model/{n}.py" for n in MODULES
    }
    expected |= {"LICENSE", "example.py", "requirements.txt", "README.md"}
    if {str(p.relative_to(dest)) for p in members} != expected:
        raise ValueError(f"Unexpected files in {dest}")
    for p in members:
        if p.suffix != ".safetensors" and re.search(
            r"/Users/|/kaggle/input/|sk-or-|KGAT_", p.read_text()
        ):
            raise ValueError(f"Review local paths or sensitive content in {p}")
    (dest / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(dest)}\n" for p in members)
    )
    print(slug, sum(p.stat().st_size for p in members))


def main():
    """Build the public model family and nine individually usable variations."""
    OUT.mkdir(parents=True, exist_ok=True)
    write(
        OUT / "model-metadata.json",
        {
            "ownerSlug": OWNER,
            "slug": "tcin",
            "title": TITLE,
            "isPrivate": False,
            "subtitle": "Trained adapters and heads for optional feedback to tool-using language agents",
            "description": OVERVIEW,
            "provenanceSources": (
                f"Original TCIN checkpoints by Denis Muradyan. {SOURCE}\n"
                "Each variation links its pinned Microsoft Harrier or Qwen3 embedding base, "
                "training notebook and dataset. Upstream base weights are fetched independently."
            ),
        },
    )
    runs = re.findall(
        r"https://www.kaggle.com/code/[^)]+",
        (ROOT / "docs/training-results.md").read_text(),
    )
    checkpoints = sorted(
        (ROOT / "outputs").glob("*/*/v*/output/*/*/checkpoint/model.json")
    )
    assert len(checkpoints) == 9
    for path in checkpoints:
        variation(path, runs)


if __name__ == "__main__":
    main()
