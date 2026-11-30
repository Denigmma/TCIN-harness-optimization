"""Stage and collect the full 270M control from the exact ablation training package."""

import argparse
import ast
import base64
import hashlib
import json
import re
import subprocess
import time

from collect_run import collect
from manage_study import CLI, status_for
from prepare_kaggle import OWNER, ROOT, STAGE, save

SOURCE = "tcin-harrier-270m-without-strategy"
TARGET = "tcin-harrier-270m-matched-reference"
LABEL = "matched_reference"
RECEIPT = ROOT / "runs/cloud/matched-reference.json"
SOURCE_SHA256 = "0f3249f98982166d4aca28033838b6817f8a6c1c501e8253b034522cd0915dfd"


def build():
    """Change only the variant argument and Kaggle identity of the archived ablation."""
    source = STAGE / SOURCE
    local_book = source / "train.ipynb"
    if not local_book.is_file():
        from tcin_harness.settings import configure

        configure(("KAGGLE_API_TOKEN",))
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [CLI, "kernels", "pull", f"{OWNER}/{SOURCE}/1", "-p", str(source), "-m"],
            check=True,
        )
        local_book = source / (SOURCE + ".ipynb")
    book = json.loads(local_book.read_text())
    code = book["cells"][1]["source"]
    if isinstance(code, str):
        code = code.splitlines(keepends=True)
        book["cells"][1]["source"] = code
    before = "VARIANT = 'without_strategy'\n"
    if code.count(before) != 1:
        raise ValueError("Expected the original ablation variant parameter")
    code[code.index(before)] = "VARIANT = 'full'\n"
    variables = {
        node.targets[0].id: node.value.value
        for node in ast.parse("".join(code)).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    if any(
        variables[k] != v
        for k, v in {
            "TIER": "harrier-270m",
            "EPOCHS": 3,
            "LIMIT": 0,
            "MICROBATCH": 1,
            "VARIANT": "full",
        }.items()
    ):
        raise ValueError("The matched full arm has a different schedule")
    actual = hashlib.sha256(
        base64.b64decode(variables["ARCHIVE"], validate=True)
    ).hexdigest()
    if variables["DIGEST"] != SOURCE_SHA256 or actual != SOURCE_SHA256:
        raise ValueError("The training package differs from ablation version 1")
    original = json.loads((source / "kernel-metadata.json").read_text())
    meta = {
        key: original[key]
        for key in (
            "language",
            "kernel_type",
            "is_private",
            "enable_gpu",
            "enable_internet",
            "dataset_sources",
        )
    }
    meta.update(
        id=f"{OWNER}/{TARGET}",
        title="TCIN Harrier 270M Matched Reference",
        code_file="train.ipynb",
    )
    folder = STAGE / TARGET
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "train.ipynb", book)
    save(folder / "kernel-metadata.json", meta)
    return folder, variables["DIGEST"]


def monitor():
    """Queue once after an existing GPU slot clears and preserve the training receipt."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    if not RECEIPT.exists():
        folder, payload = build()
        ledger = ROOT / "runs/cloud/study-ledger.json"
        while ledger.exists():
            jobs = json.loads(ledger.read_text())
            if (
                not any(j["phase"] == "pending" for j in jobs)
                and sum(j["phase"] == "running" for j in jobs) < 2
            ):
                break
            time.sleep(30)
        response = subprocess.run(
            [
                CLI,
                "kernels",
                "push",
                "-p",
                str(folder),
                "-t",
                "32400",
                "--accelerator",
                "NvidiaTeslaT4",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        version = re.search(
            r"version (\d+) successfully pushed", response.stdout, re.IGNORECASE
        )
        if not version:
            raise RuntimeError(
                f"Verify the remote receipt before resubmitting: {response.stdout[-450:]}"
            )
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        save(
            RECEIPT,
            {
                "kernel": f"{OWNER}/{TARGET}",
                "version": int(version[1]),
                "payload_sha256": payload,
            },
        )
        print("Submitted", json.loads(RECEIPT.read_text()), flush=True)
    run = json.loads(RECEIPT.read_text())
    ref = f"{run['kernel']}/{run['version']}"
    while True:
        status = status_for(ref)
        if "COMPLETE" in status:
            collect("harrier-270m", run["version"], LABEL)
            break
        if any(word in status for word in ("ERROR", "CANCEL", "FAILED")):
            raise RuntimeError(f"Inspect {ref}: {status}")
        time.sleep(30)
    destination = ROOT / "outputs/harrier-270m" / LABEL / f"v{run['version']}"
    book = next(destination.rglob("training-executed.ipynb"))
    save(
        destination / "ablation-source.json",
        {
            **run,
            "same_package_as": f"{OWNER}/{SOURCE}/1",
            "executed_notebook_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        },
    )
    print("Matched full-arm results verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        monitor()
    else:
        print(*build())
