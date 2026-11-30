"""Verify the normal server command and unmodified pilot notebook over loopback."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from .kaggle import backup_database

ROOT = Path(__file__).resolve().parents[2]


def empty_port():
    """Ask the OS for a candidate ephemeral loopback port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def sandbox_environment(directory):
    """Give the verifier an empty home and no provider credentials."""
    env = {
        k: os.environ[k]
        for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")
        if k in os.environ
    }
    env.update(
        HOME=str(directory),
        JUPYTER_PATH=str(directory / "jupyter"),
        IPYTHONDIR=str(directory / "ipython"),
        JUPYTER_RUNTIME_DIR=str(directory / "jupyter-runtime"),
        TCIN_ENABLE_LIVE="0",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH=str(ROOT / "src"),
    )
    return env


def wait_for_http(url, process):
    """Require a local HTTP 200 from the launched server."""
    for _ in range(150):
        if process.poll() is not None:
            raise RuntimeError("The ordinary server exited before startup")
        try:
            if (
                httpx.get(url + "/health", timeout=1, trust_env=False).json()["status"]
                == "ok"
            ):
                return
        except httpx.ConnectError:
            time.sleep(0.1)
    raise TimeoutError("No HTTP response from the ordinary server")


def record_vote(client):
    """Submit five complete pairs and a participant preference using real routes."""
    html = client.get("/")
    assert html.status_code == 200 and 'id="vote-form"' in html.text
    assert client.get("/static/app.js").status_code == 200
    response = client.post("/api/login", json={"name": "qa-voter", "consent": True})
    response.raise_for_status()
    recovery = response.json()["recovery"]
    catalog = client.get("/api/me").json()["catalog"]
    assert {a["id"] for a in catalog["actors"]} == {"offline-scripted"}
    response = client.post(
        "/api/chats",
        json={"actor": "offline-scripted", "harness": "native", "advisor": "demo"},
    )
    response.raise_for_status()
    chat = response.json()["id"]
    for i in range(1, 6):
        response = client.post(
            f"/api/chats/{chat}/turns",
            json={
                "request_id": f"qa-request-{i:02}",
                "message": f"Inspect the service catalogue. Follow-up {i}.",
            },
        )
        response.raise_for_status()
        turn = response.json()["turns"][-1]
        assert turn["status"] == "done" and turn["a"] and turn["b"]
    response = client.post(
        f"/api/chats/{chat}/votes",
        json={"winner": "tie", "seq": 5, "tags": {"a": ["clarity"]}},
    )
    response.raise_for_status()
    return chat, recovery, client.cookies.get("tcin_participant")


def verify(directory):
    """Restore a real voter's snapshot in a separate notebook-started server."""
    import nbformat
    from nbclient import NotebookClient
    from nbformat.v4 import new_code_cell

    env = sandbox_environment(directory)
    first_port = empty_port()
    first_url = f"http://127.0.0.1:{first_port}"
    database = directory / "first/pilot.sqlite3"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "testing.server.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(first_port),
            "--no-access-log",
        ],
        cwd=ROOT,
        env={**env, "TCIN_PILOT_DB": str(database)},
    )
    try:
        wait_for_http(first_url, proc)
        with httpx.Client(base_url=first_url, timeout=30, trust_env=False) as first:
            chat, recovery, cookie = record_vote(first)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    mounted = directory / "input"
    backup_database(database, mounted / "private-study/tcin-pilot/pilot.sqlite3")
    port = empty_port()
    notebook = nbformat.read(ROOT / "notebooks/pilot.ipynb", as_version=4)
    nbformat.validate(notebook)
    kernel = "tcin-pilot-verification"
    kernel_dir = directory / "jupyter/kernels" / kernel
    kernel_dir.mkdir(parents=True)
    (kernel_dir / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [
                    sys.executable,
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                "display_name": kernel,
                "language": "python",
            }
        )
    )
    env.update(
        TCIN_PILOT_PROJECT=str(directory / "unpacked"),
        TCIN_PILOT_TEMP=str(directory / "resumed"),
        TCIN_PILOT_INPUT=str(mounted),
        TCIN_PILOT_OUTPUT=str(directory / "output"),
        TCIN_PILOT_PORT=str(port),
    )
    # Kernel discovery runs in the verifier; the actual kernel receives the clean environment.
    previous = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = env["JUPYTER_PATH"]
    try:
        nb = NotebookClient(
            notebook,
            kernel_name=kernel,
            timeout=120,
            resources={"metadata": {"path": str(directory)}},
        )
        with nb.setup_kernel(env=env):
            try:
                for idx, cell in enumerate(notebook.cells):
                    if cell.cell_type == "code":
                        nb.execute_cell(cell, idx)
                url = f"http://127.0.0.1:{port}"
                with httpx.Client(base_url=url, trust_env=False) as restored:
                    assert restored.get("/health").status_code == 200
                    assert restored.get("/api/me").status_code == 401
                    restored.cookies.set("tcin_participant", cookie)
                    assert restored.get("/api/me").json()["chats"][0]["completed"] == 5
                with httpx.Client(base_url=url, trust_env=False) as fresh:
                    assert (
                        fresh.post(
                            "/api/login", json={"name": "qa-voter", "consent": True}
                        ).status_code
                        == 401
                    )
                    fresh.post(
                        "/api/login",
                        json={
                            "name": "qa-voter",
                            "consent": True,
                            "recovery": recovery,
                        },
                    ).raise_for_status()
                    detail = fresh.get("/api/chats/" + chat).json()
                    assert (
                        len(detail["turns"]) == 5
                        and detail["votes"][0]["winner"] == "tie"
                    )
                    assert detail["votes"][0]["tags"] == {"a": ["clarity"]}
                    follow = fresh.post(
                        f"/api/chats/{chat}/turns",
                        json={
                            "request_id": "returned-06",
                            "message": "Check that reservation again.",
                        },
                    )
                    follow.raise_for_status()
                    assert follow.json()["turns"][-1]["seq"] == 6
            finally:
                stop = new_code_cell(
                    "p = globals().get('pilot')\nif p is not None:\n    p.close()"
                )
                notebook.cells.append(stop)
                nb.execute_cell(stop, len(notebook.cells) - 1)
    finally:
        if previous is None:
            os.environ.pop("JUPYTER_PATH", None)
        else:
            os.environ["JUPYTER_PATH"] = previous
    assert (directory / "output/tcin-pilot/pilot.sqlite3").is_file()
    print(
        "Verified loopback HTTP, five paired turns, vote, notebook bootstrap, cookie, device recovery and turn six."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="tcin-pilot-verify-") as tmp:
        verify(Path(tmp))
