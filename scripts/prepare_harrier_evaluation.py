"""Build the standalone GPU evaluation notebook for both completed full Harrier runs."""

import base64
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, SLUG, STAGE, save

EVALUATION = "tcin-harrier-policy-evaluation"
TRAINING = ("tcin-harrier-270m", "tcin-harrier-0-6b")


def build():
    """Embed the reviewed evaluation sources and attach exactly two kernels and one dataset."""
    notebook = ROOT / "notebooks/evaluate_harrier.ipynb"
    files = sorted((ROOT / "src/tcin_model").glob("*.py"))
    files.extend(sorted((ROOT / "src/tcin_harness").glob("*.py")))
    files.extend(
        [
            ROOT / "testing/bench/collect_branches.py",
            ROOT / "configs/encoders.json",
            ROOT / "configs/actors.json",
            notebook,
        ]
    )
    blob = io.BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    payload = blob.getvalue()
    source = (
        "PAYLOAD = " + repr(base64.b64encode(payload).decode("ascii")) + "\n"
        "EXPECTED_DIGEST = "
        + repr(hashlib.sha256(payload).hexdigest())
        + "\n"
        + (ROOT / "scripts/kaggle_eval_entry.py").read_text()
    )
    book = json.loads(notebook.read_text())
    book["cells"] = [
        book["cells"][0],
        {
            "cell_type": "code",
            "id": "execute-policy-evaluation",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": source.splitlines(keepends=True),
        },
    ]
    target = STAGE / EVALUATION
    target.mkdir(parents=True, exist_ok=True)
    save(target / "evaluate.ipynb", book)
    save(
        target / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{EVALUATION}",
            "title": "TCIN Harrier Policy Evaluation",
            "code_file": "evaluate.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{SLUG}"],
            "competition_sources": [],
            "kernel_sources": [f"{OWNER}/{source}" for source in TRAINING],
        },
    )
    return target


if __name__ == "__main__":
    print(build())
