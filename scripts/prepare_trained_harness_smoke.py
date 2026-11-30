"""Package the private CPU checkpoint integration notebook."""

import base64
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, STAGE, save

JOB = "tcin-trained-harness-smoke"
NOTEBOOK = "notebooks/trained-harness-smoke.ipynb"


def build():
    """Embed harness and evaluator source with the pinned Harrier weight digests."""
    paths = [
        ROOT / NOTEBOOK,
        ROOT / "configs/encoders.json",
        ROOT / "configs/actors.json",
        ROOT / "testing/bench/collect_branches.py",
        ROOT / "testing/bench/journal.py",
        ROOT / "testing/bench/run_pairs.py",
        ROOT / "testing/bench/trained_harness_smoke.py",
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
            "EXECUTED_NAME = 'trained-harness-smoke-executed.ipynb'",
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
    save(stage / "trained-harness-smoke.ipynb", book)
    save(
        stage / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{JOB}",
            "title": "TCIN Trained Harness Smoke",
            "code_file": "trained-harness-smoke.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [
                f"{OWNER}/tcin-harrier-270m",
            ],
        },
    )
    return stage


if __name__ == "__main__":
    print(build())
