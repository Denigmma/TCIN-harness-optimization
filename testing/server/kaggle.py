"""Run a temporary pilot from a Kaggle notebook and preserve its private database."""

import contextlib
import hashlib
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Event, Thread
from urllib.error import URLError
from urllib.request import urlopen


def backup_database(source, destination):
    """Make a consistent, standalone SQLite snapshot and replace it atomically."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        raise ValueError("The live database and the backup must be separate")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with (
            contextlib.closing(
                sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
            ) as src,
            contextlib.closing(sqlite3.connect(temp)) as dst,
        ):
            if not src.execute(
                "SELECT 1 FROM sqlite_master WHERE name='chats'"
            ).fetchone():
                raise ValueError("Not a TCIN participant database")
            src.backup(dst, pages=128)
            dst.execute("PRAGMA journal_mode=DELETE")
            if dst.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("SQLite integrity check failed")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def restore_database(database, snapshot, mounted, restore=None):
    """Resume the working copy, or select a unique saved private snapshot."""
    if database.exists():
        return
    if restore is not None:
        source = Path(restore)
    elif snapshot.exists():
        source = snapshot
    else:
        matches = sorted(mounted.rglob("tcin-pilot/pilot.sqlite3"))
        if len(matches) > 1:
            raise ValueError(
                "Select a previous snapshot explicitly with RESTORE_SNAPSHOT"
            )
        source = next(iter(matches), None)
    if source:
        backup_database(source, database)


def checkpoint_index(mounted, destination):
    """Expose complete artifacts under stable IDs across different Kaggle mounts."""
    destination.mkdir(parents=True, exist_ok=True)
    ids = []
    for manifest in sorted(mounted.rglob("model.json")):
        folder = manifest.parent
        relevant = [
            manifest,
            folder / "heads.safetensors",
            folder / "adapter/adapter_config.json",
            folder / "adapter/adapter_model.safetensors",
        ]
        if not all(p.is_file() for p in relevant):
            continue
        with manifest.open() as fp:
            spec = json.load(fp)
        if spec.get("format") != 1 or "model_id" not in spec.get("encoder", {}):
            continue
        digest = hashlib.sha256()
        for file in relevant:
            with file.open("rb") as fp:
                digest.update(hashlib.file_digest(fp, "sha256").digest())
        label = (
            spec["encoder"]["model_id"].split("/")[-1]
            + "-"
            + spec["encoder"]["variant"]
        )
        identifier = (
            re.sub(r"[^A-Za-z0-9_.-]", "-", label)[:84] + "-" + digest.hexdigest()[:16]
        )
        if identifier not in ids:
            index = destination / identifier
            index.mkdir()
            for item in (manifest, relevant[1], folder / "adapter"):
                (index / item.name).symlink_to(
                    item.resolve(), target_is_directory=item.is_dir()
                )
            ids.append(identifier)
    return ids


class PilotSession:
    """Own a loopback server, optional invited HTTPS endpoint and periodic snapshots."""

    def __init__(self, *, project, temporary, output, mounted, port=8000):
        self.project = Path(project).resolve()
        self.temporary = Path(temporary)
        self.temporary.mkdir(parents=True, exist_ok=True)
        self.database = self.temporary / "pilot.sqlite3"
        self.snapshot = Path(output) / "tcin-pilot/pilot.sqlite3"
        self.mounted = Path(mounted)
        self.port = port
        self.local_url = f"http://127.0.0.1:{port}"
        self.public_url = None
        self.process = None
        self._stopped = Event()
        self._thread = None
        self._ngrok = None
        self._tunnel = None
        self.last_backup_error = None

    def backup(self):
        """Persist the active participant sessions and vote state in notebook outputs."""
        backup_database(self.database, self.snapshot)
        return self.snapshot

    def _periodic_backup(self):
        while not self._stopped.wait(60):
            try:
                self.backup()
                self.last_backup_error = None
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.last_backup_error = type(exc).__name__
                print(
                    f"Snapshot failed ({self.last_backup_error}). Retry is scheduled.",
                    flush=True,
                )

    def start(
        self, *, trained=False, live=False, tunnel=False, restore=None, secret=None
    ):
        """Launch the service. Retrieve credentials only for explicitly enabled modes."""
        if self.process is not None or self._stopped.is_set():
            raise RuntimeError("Create a fresh PilotSession to start the server again")
        trained = trained or live
        index_dir = Path(tempfile.mkdtemp(prefix="checkpoints-", dir=self.temporary))
        self.checkpoints = checkpoint_index(self.mounted, index_dir) if trained else []
        if trained:
            if not self.checkpoints:
                raise ValueError(
                    "Attach the saved training outputs containing a complete adapter"
                )
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable the Kaggle GPU accelerator for trained TCIN")
        restore_database(self.database, self.snapshot, self.mounted, restore)
        env = os.environ.copy()
        for name in ("OPENROUTER_API_KEY", "TCIN_BASE_MODEL_DIR", "TCIN_PILOT_INVITE"):
            env.pop(name, None)
        instance = secrets.token_hex(16)
        env.update(
            TCIN_PILOT_INSTANCE=instance,
            TCIN_ENABLE_LIVE="1" if live else "0",
            TCIN_CHECKPOINT_ROOT=str(index_dir),
            TCIN_PILOT_DB=str(self.database),
            PYTHONPATH=os.pathsep.join([str(self.project / "src"), str(self.project)]),
            HF_HUB_DISABLE_XET="1",
            TOKENIZERS_PARALLELISM="false",
        )
        if (live or tunnel) and secret is None:
            from kaggle_secrets import UserSecretsClient

            secret = UserSecretsClient().get_secret
        if live:
            env["OPENROUTER_API_KEY"] = secret("OPENROUTER_API_KEY")
        if tunnel:
            from pyngrok import conf, ngrok

            invite = secrets.token_urlsafe(24)
            env["TCIN_PILOT_INVITE"] = invite
            token = secret("NGROK_AUTHTOKEN")
            agent_dir = Path(tempfile.mkdtemp(prefix="ngrok-", dir=self.temporary))
            self._ngrok = conf.PyngrokConfig(
                auth_token=token,
                ngrok_path=str(agent_dir / "ngrok"),
                config_path=str(agent_dir / "ngrok.yml"),
            )
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "testing.server.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.port),
                    "--proxy-headers",
                    "--forwarded-allow-ips",
                    "127.0.0.1",
                    "--no-access-log",
                    "--timeout-graceful-shutdown",
                    "120",
                ],
                cwd=self.project,
                env=env,
            )
            for _ in range(150):
                if self.process.poll() is not None:
                    raise RuntimeError("The pilot server exited before startup")
                try:
                    with urlopen(self.local_url + "/health", timeout=1) as response:
                        if response.status == 200:
                            if json.load(response).get("instance") != instance:
                                raise RuntimeError(
                                    "Pilot port is occupied by a different server"
                                )
                            break
                except (OSError, URLError):
                    time.sleep(0.2)
            else:
                raise RuntimeError("Local pilot server did not become ready")
            self.backup()
            self._thread = Thread(target=self._periodic_backup, daemon=True)
            self._thread.start()
            if tunnel:
                self._tunnel = ngrok.connect(
                    self.port, "http", pyngrok_config=self._ngrok
                )
                if not self._tunnel.public_url.startswith("https://"):
                    raise RuntimeError("The tunnel did not provide HTTPS")
                self.public_url = self._tunnel.public_url + "/join/" + invite
        except BaseException:
            self.close()
            raise
        return self.public_url or self.local_url

    def close(self):
        """Disconnect the public endpoint, drain the server and snapshot SQLite."""
        self._stopped.set()
        if self._ngrok is not None:
            from pyngrok import ngrok

            if self._tunnel is not None:
                with contextlib.suppress(Exception):
                    ngrok.disconnect(
                        self._tunnel.public_url, pyngrok_config=self._ngrok
                    )
            with contextlib.suppress(Exception):
                ngrok.kill(pyngrok_config=self._ngrok)
            self._tunnel = None
            self._ngrok = None
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=130)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self._thread:
            self._thread.join()
        if self.database.exists():
            self.backup()
