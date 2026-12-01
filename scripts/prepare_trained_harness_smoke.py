"""Package the private CPU checkpoint integration notebook."""

import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, STAGE, save

JOB = "tcin-trained-harness-smoke"
NOTEBOOK = "notebooks/trained-harness-smoke.ipynb"


def build(
    job=JOB,
    notebook=NOTEBOOK,
    title="TCIN Trained Harness Smoke",
    kernel="tcin-harrier-270m",
    extra=(),
):
    """Embed harness and evaluator source with the pinned Harrier weight digests."""
    paths = [
        ROOT / notebook,
        ROOT / "configs/encoders.json",
        ROOT / "configs/actors.json",
        ROOT / "testing/bench/collect_branches.py",
        ROOT / "testing/bench/journal.py",
        ROOT / "testing/bench/run_pairs.py",
        ROOT / "testing/bench/trained_harness_smoke.py",
        ROOT / "testing/bench/manifests/cpu-harrier-v1.json",
    ]
    paths.extend(ROOT / name for name in extra)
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
            f"SOURCE_NOTEBOOK = {notebook!r}",
            f"EXECUTED_NAME = {Path(notebook).stem + '-executed.ipynb'!r}",
            (ROOT / "scripts/kaggle_eval_entry.py").read_text(),
        ]
    )
    book = json.loads((ROOT / notebook).read_text())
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
    stage = STAGE / job
    stage.mkdir(parents=True, exist_ok=True)
    save(stage / Path(notebook).name, book)
    save(
        stage / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{job}",
            "title": title,
            "code_file": Path(notebook).name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [
                f"{OWNER}/{kernel}",
            ],
        },
    )
    return stage


if __name__ == "__main__":
    print(build())
