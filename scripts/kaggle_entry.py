"""Execute the embedded training notebook in the Kaggle kernel, streaming real cell output."""

import base64
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

import nbformat
from IPython.display import Markdown, display
from nbclient import NotebookClient

# The packager places the experiment settings and archive digest above this source.
data = base64.b64decode(ARCHIVE)  # noqa: F821
assert hashlib.sha256(data).hexdigest() == DIGEST  # noqa: F821
project = Path("/kaggle/temp/tcin-source")
project.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(data)) as bundle:
    bundle.extractall(project)

source = Path("/kaggle/input")
if len(list(source.rglob("annotated/records.jsonl"))) != 2:
    restored = Path("/kaggle/temp/tcin-data")
    for name in ("tau-retail", "service-world"):
        candidates = list(source.rglob(name + ".zip"))
        if len(candidates) != 1:
            raise ValueError(f"Missing dataset folder or archive for {name}")
        with ZipFile(candidates[0]) as archive:
            target = (
                restored
                if any(p.startswith(name + "/") for p in archive.namelist())
                else restored / name
            )
            archive.extractall(target)
    source = restored
assert len(list(source.rglob("annotated/records.jsonl"))) == 2
out = Path("/kaggle/working/output")
os.environ.update(
    TCIN_PROJECT_ROOT=str(project),
    TCIN_DATA_ROOT=str(source),
    TCIN_OUTPUT_DIR=str(out),
    TCIN_ENCODER=TIER,  # noqa: F821
    TCIN_MICROBATCH=str(MICROBATCH),  # noqa: F821
    TCIN_VARIANT=VARIANT,  # noqa: F821
    TCIN_EPOCHS=str(EPOCHS),  # noqa: F821
    TCIN_LIMIT=str(LIMIT),  # noqa: F821
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_DISABLE_XET="1",
)


class TrainingNotebook(NotebookClient):
    """Display inner training output while preserving actual cell records."""

    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "execute_input" and cell_index > 0:
            section = self.nb.cells[cell_index - 1]
            if section.cell_type == "markdown":
                display(Markdown(section.source))
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        if msg["msg_type"] == "display_data":
            display(msg["content"]["data"], raw=True)
        return super().process_message(msg, cell, cell_index)


executed = nbformat.read(project / "notebooks/train_tcin.ipynb", as_version=4)
executed.metadata["tcin"] = {"requested_microbatch": MICROBATCH, "effective_batch": 8}  # noqa: F821
try:
    TrainingNotebook(
        executed,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(project)}},
    ).execute()
finally:
    out.mkdir(exist_ok=True)
    nbformat.write(executed, out / "training-executed.ipynb")
