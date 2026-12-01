"""Package the frozen two-checkpoint scope audit for one private Kaggle GPU session."""

import base64
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_kaggle import OWNER, ROOT, STAGE, save

SLUG = "tcin-qwen-capacity-v1"
NAME = "qwen-capacity-v1.ipynb"


def build(slug=SLUG, name=NAME, *, probe=False):
    """Include reviewed source, frozen reference panels and their original licenses."""
    note = ROOT / "notebooks" / name
    files = [
        note,
        ROOT / "testing/bench/qwen_capacity.py",
        ROOT / "testing/bench/external_transfer.py",
        ROOT / "testing/bench/manifests/qwen-capacity-v1.json",
        ROOT / "LICENSE",
    ]
    if probe:
        files.append(ROOT / "testing/bench/qwen_representation.py")
    for folder in ("api-bank", "toolace-transfer"):
        origin = ROOT / "data" / folder
        files.extend(
            [
                origin / "SOURCE-LICENSE",
                origin / "annotated/manifest.json",
                origin / "annotated/transfer.jsonl",
            ]
        )
    files.extend(
        ROOT / "data/api-bank/annotated" / n
        for n in ("catalogue.json", "frequency-support.json", "dialogues.json")
    )
    for path in ("tcin_model", "tcin_harness"):
        files.extend(sorted((ROOT / "src" / path).glob("*.py")))
    blob = io.BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    src = blob.getvalue()
    runner = "\n".join(
        [
            f"PAYLOAD = {base64.b64encode(src).decode()!r}",
            f"EXPECTED_DIGEST = {hashlib.sha256(src).hexdigest()!r}",
            f"SOURCE_NOTEBOOK = {'notebooks/' + name!r}",
            f"EXECUTED_NAME = {'executed-' + name!r}",
            (ROOT / "scripts/kaggle_eval_entry.py").read_text(),
        ]
    )
    book = json.loads(note.read_text())
    book["cells"] = [
        book["cells"][0],
        {
            "cell_type": "code",
            "id": "capacity",
            "source": runner.splitlines(keepends=True),
            "outputs": [],
            "execution_count": None,
            "metadata": {},
        },
    ]
    stage = STAGE / slug
    stage.mkdir(exist_ok=True, parents=True)
    save(stage / name, book)
    save(
        stage / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{slug}",
            "title": "TCIN Qwen Representation v1"
            if probe
            else "TCIN Qwen Capacity v1",
            "code_file": name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [f"{OWNER}/tcin-qwen3-8b"]
            if probe
            else [f"{OWNER}/tcin-qwen3-4b", f"{OWNER}/tcin-qwen3-8b"],
        },
    )
    return stage


if __name__ == "__main__":
    print(build())
