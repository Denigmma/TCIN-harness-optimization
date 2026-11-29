"""Execute a self-contained evaluation notebook and retain its cell outputs for download."""

import base64
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

import nbformat
from IPython.display import display
from nbclient import NotebookClient

source = base64.b64decode(PAYLOAD)  # noqa: F821
if hashlib.sha256(source).hexdigest() != EXPECTED_DIGEST:  # noqa: F821
    raise ValueError("Embedded evaluation source checksum mismatch")
project = Path("/kaggle/temp/tcin-evaluation")
project.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(source)) as archive:
    archive.extractall(project)
out = Path("/kaggle/working/output")
out.mkdir(parents=True, exist_ok=True)
os.environ.update(
    TCIN_PROJECT_ROOT=str(project),
    TCIN_OUTPUT_DIR=str(out),
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_DISABLE_XET="1",
)


class ExecutedReport(NotebookClient):
    """Mirror progress while retaining the original code and output of each cell."""

    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        if msg["msg_type"] == "display_data":
            display(msg["content"]["data"], raw=True)
        return super().process_message(msg, cell, cell_index)


book = nbformat.read(
    project / globals().get("SOURCE_NOTEBOOK", "notebooks/evaluate_harrier.ipynb"),
    as_version=4,
)
try:
    ExecutedReport(
        book,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(project)}},
    ).execute()
finally:
    nbformat.write(
        book, out / globals().get("EXECUTED_NAME", "evaluation-executed.ipynb")
    )
