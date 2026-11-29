"""Package the private CPU-only Kaggle latency notebook with two existing inputs."""

import base64
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, SLUG, STAGE, save

JOB = "tcin-harrier-cpu-inference"
NOTEBOOK = "notebooks/cpu-inference.ipynb"


def build():
    """Embed only reviewable source code, registries and the preselected audit IDs."""
    paths = [
        ROOT / NOTEBOOK,
        ROOT / "configs/encoders.json",
        ROOT / "configs/actors.json",
        ROOT / "testing/bench/collect_branches.py",
        ROOT / "testing/bench/cpu_inference.py",
        ROOT / "testing/bench/manifests/cpu-harrier-v1.json",
    ]
    for package in ("tcin_model", "tcin_harness"):
        paths.extend(sorted((ROOT / "src" / package).glob("*.py")))
    blob = io.BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT))
    payload = blob.getvalue()
    source = "\n".join(
        [
            f"PAYLOAD = {base64.b64encode(payload).decode()!r}",
            f"EXPECTED_DIGEST = {hashlib.sha256(payload).hexdigest()!r}",
            f"SOURCE_NOTEBOOK = {NOTEBOOK!r}",
            "EXECUTED_NAME = 'cpu-inference-executed.ipynb'",
            (ROOT / "scripts/kaggle_eval_entry.py").read_text(),
        ]
    )
    book = json.loads((ROOT / NOTEBOOK).read_text())
    book["cells"] = [
        book["cells"][0],
        {
            "cell_type": "code",
            "id": "execute-cpu-bench",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": source.splitlines(keepends=True),
        },
    ]
    stage = STAGE / JOB
    stage.mkdir(parents=True, exist_ok=True)
    save(stage / "cpu-inference.ipynb", book)
    save(
        stage / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{JOB}",
            "title": "TCIN Harrier CPU Inference",
            "code_file": "cpu-inference.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{SLUG}"],
            "competition_sources": [],
            "kernel_sources": [
                f"{OWNER}/tcin-harrier-270m",
                f"{OWNER}/tcin-harrier-0-6b",
            ],
        },
    )
    return stage


if __name__ == "__main__":
    print(build())
