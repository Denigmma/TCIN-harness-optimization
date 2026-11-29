"""Package frozen ToolACE prefixes and executable source for a private CPU evaluation."""

import base64
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, STAGE, save

JOB = "tcin-toolace-transfer"
NOTEBOOK = "notebooks/toolace-transfer.ipynb"


def build():
    """Create an auditable notebook bundle without training data, weights, keys or raw APIs."""
    data = ROOT / "data/toolace-transfer/annotated"
    paths = [
        ROOT / NOTEBOOK,
        ROOT / "testing/bench/external_transfer.py",
        ROOT / "testing/bench/toolace_transfer.py",
        ROOT / "configs/catalogue-retrieval.json",
        ROOT / "testing/bench/results/dense-baseline/threshold.json",
        ROOT / "testing/bench/manifests/cpu-harrier-v1.json",
        ROOT / "data/toolace-transfer/SOURCE-LICENSE",
        ROOT / "LICENSE",
        data / "manifest.json",
        data / "transfer.jsonl",
        *sorted((ROOT / "src/tcin_model").glob("*.py")),
    ]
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
            "EXECUTED_NAME = 'toolace-transfer-executed.ipynb'",
            (ROOT / "scripts/kaggle_eval_entry.py").read_text(),
        ]
    )
    book = json.loads((ROOT / NOTEBOOK).read_text())
    book["cells"] = [
        book["cells"][0],
        {
            "cell_type": "code",
            "id": "run-transfer",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": source.splitlines(keepends=True),
        },
    ]
    stage = STAGE / JOB
    stage.mkdir(parents=True, exist_ok=True)
    save(stage / "toolace-transfer.ipynb", book)
    save(
        stage / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{JOB}",
            "title": "TCIN ToolACE Transfer",
            "code_file": "toolace-transfer.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [f"{OWNER}/tcin-harrier-270m"],
        },
    )
    return stage


if __name__ == "__main__":
    print(build())
