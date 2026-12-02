"""Run an isolated official Codex app-server process with bounded dynamic client tools."""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import queue
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .codex_wire import CLIENT_PROFILE, CodexWire, compact

VERSION = "0.171.0"


def endpoint(wire, nonce):
    """Serve Responses only on the private loopback socket with a per-episode credential."""

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/v1/responses":
                self.send_error(404)
                return
            if not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + nonce
            ):
                self.send_error(403)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("Invalid Codex request length")
                body = wire.decide(json.loads(self.rfile.read(length)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # noqa: BLE001 - propagate through the app-server thread
                if wire.error is None:
                    wire.error = exc
                self.send_error(400, "Benchmark request rejected")

    return Endpoint


def input_parts(content):
    """Translate a user message with validated local attachments into app-server input."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [
        {"type": "text", "text": p["text"]}
        if p["type"] == "text"
        else {"type": "image", "url": p["image_url"]["url"]}
        for p in content
    ]


def transcript(history):
    """Recover a completed canonical turn as typed stateless Responses items."""
    items = []
    for msg in history:
        role = msg["role"]
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
            continue
        if role not in ("assistant", "user"):
            continue
        if content := msg.get("content"):
            parts = []
            for part in input_parts(content):
                if part["type"] == "image":
                    parts.append({"type": "input_image", "image_url": part["url"]})
                else:
                    parts.append(
                        {
                            "type": "output_text"
                            if role == "assistant"
                            else "input_text",
                            "text": part["text"],
                        }
                    )
            items.append({"role": role, "type": "message", "content": parts})
        for call in msg.get("tool_calls", []):
            items.append(
                {"type": "function_call", "call_id": call["id"], **call["function"]}
            )
    return items


class CodexEpisode:
    """One real CLI process, provider gateway, isolated working directory and app-server thread."""

    def __init__(self, resources, post_responses):
        self.resources = resources
        self.post_responses = post_responses
        self.proc = None
        self.thread = None
        self.serial = 0
        self.events = queue.Queue()
        self.tool_requests = {}
        self.previous = None
        self.identity = None

    def _open(self, session):
        binary = os.environ.get("TCIN_CODEX_BIN") or shutil.which("codex")
        if not binary:
            raise RuntimeError(
                f"Install the official Codex CLI {VERSION} to run this arm"
            )
        binary = str(Path(binary).resolve(strict=True))
        root = Path(
            self.resources.enter_context(
                tempfile.TemporaryDirectory(prefix="tcin-codex-")
            )
        ).resolve()
        home, cwd, tmp, config = [root / n for n in ("home", "work", "tmp", "codex")]
        for path in (home, cwd, tmp, config):
            path.mkdir(mode=0o700)
        token = secrets.token_urlsafe(32)
        self.wire = CodexWire(cwd)
        server = self.resources.enter_context(
            HTTPServer(("127.0.0.1", 0), endpoint(self.wire, token))
        )
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        self.resources.callback(server.shutdown)
        (config / "config.toml").write_text(
            f"""
model_provider = "tcin"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"

[model_providers.tcin]
name = "TCIN bounded OpenRouter"
base_url = "http://127.0.0.1:{server.server_port}/v1"
wire_api = "responses"
env_key = "TCIN_LOOPBACK_TOKEN"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0

[agents]
enabled = false
[skills.bundled]
enabled = false
[features]
shell_tool = false
unified_exec = false
apps = false
goals = false
code_mode = false
browser_use = false
view_image = false
[analytics]
enabled = false
"""
        )
        env = {
            "CODEX_HOME": str(config),
            "HOME": str(home),
            "TMPDIR": str(tmp),
            "PATH": "/usr/bin:/bin",
            # Private benchmark workers use only the registered loopback provider.
            # Block the CLI marketplace's background Git transport and its checkout.
            "GIT_ALLOW_PROTOCOL": "",
            "TZ": "UTC",
            "LANG": "C.UTF-8",
            "TCIN_LOOPBACK_TOKEN": token,
        }
        version = subprocess.run(
            [binary, "--version"],
            env=env,
            cwd=cwd,
            capture_output=True,
            timeout=10,
            check=True,
        )
        if version.stdout.decode().strip() != "codex-cli " + VERSION:
            raise RuntimeError(f"This Codex protocol requires pinned CLI {VERSION}")
        self.proc = subprocess.Popen(
            [binary, "app-server", "--strict-config", "--listen", "stdio://"],
            env=env,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.resources.callback(self._close)
        threading.Thread(target=self._read, daemon=True).start()
        self._rpc(
            "initialize",
            {
                "clientInfo": {"name": "tcin", "version": "1"},
                "capabilities": {"experimentalApi": True},
            },
        )
        self._send({"method": "initialized"})
        actor = session.actor_entry["id"]
        result = self._rpc(
            "thread/start",
            {
                "model": CLIENT_PROFILE,
                "modelProvider": "tcin",
                "allowProviderModelFallback": False,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "ephemeral": True,
                "cwd": str(cwd),
                "developerInstructions": session.history[0]["content"],
                "dynamicTools": [
                    {
                        "type": "function",
                        "name": s["name"],
                        "description": s["description"],
                        "inputSchema": s["parameters"],
                        "deferLoading": False,
                    }
                    for s in session.schemas
                ],
            },
        )
        self.thread = result["thread"]["id"]
        self.identity = (actor, session.schemas)
        initial = transcript(session.history[1:-1])
        if initial:
            self._rpc(
                "thread/inject_items", {"threadId": self.thread, "items": initial}
            )

    def _close(self):
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.events.put(json.loads(line))
        finally:
            self.events.put(None)

    def _send(self, obj):
        self.proc.stdin.write(compact(obj) + b"\n")
        self.proc.stdin.flush()

    def _next(self, deadline):
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError("Codex did not complete its bounded turn")
        try:
            event = self.events.get(timeout=wait)
        except queue.Empty as err:
            raise TimeoutError("Codex did not return an app-server event") from err
        if self.wire.error:
            raise self.wire.error
        if event is None:
            raise RuntimeError("Codex app server stopped before acknowledging the turn")
        if "id" in event and "method" in event:
            if (
                event["method"] != "item/tool/call"
                or event["params"].get("threadId") != self.thread
            ):
                raise RuntimeError("Unexpected Codex app-server request")
            call_id = event["params"]["callId"]
            if call_id in self.tool_requests or call_id not in self.wire.pending:
                raise ValueError("Unexpected or duplicate dynamic tool request")
            self.tool_requests[call_id] = event
            # The app server can announce a parallel batch in any order. Run mutations
            # in the provider's recorded order once their actual callbacks arrive.
            while self.wire.pending:
                first = next(iter(self.wire.pending))
                if first not in self.tool_requests:
                    break
                req = self.tool_requests.pop(first)
                self._send(
                    {"id": req["id"], "result": self.wire.dispatch(req["params"])}
                )
        return event

    def _rpc(self, method, params):
        self.serial += 1
        self._send({"id": self.serial, "method": method, "params": params})
        deadline = time.monotonic() + 40
        while True:
            event = self._next(deadline)
            if event.get("id") == self.serial and "method" not in event:
                if "error" in event:
                    raise RuntimeError(
                        f"Codex rejected {method}: {event['error'].get('message', 'unknown error')[:160]}"
                    )
                return event["result"]

    def run(self, session):
        """Continue the same process for the other participant turn while keeping arms isolated."""
        continuing = self.proc is not None
        if not continuing:
            self._open(session)
        elif (
            self.identity != (session.actor_entry["id"], session.schemas)
            or self.previous != session.history[:-1]
        ):
            raise ValueError(
                "Codex episode history or catalogue belongs to a different arm"
            )
        self.wire.begin(session, self.post_responses)
        deadline = time.monotonic() + 1800
        try:
            result = self._rpc(
                "turn/start",
                {
                    "threadId": self.thread,
                    "input": input_parts(session.history[-1]["content"]),
                },
            )
            turn_id = result["turn"]["id"]
            while True:
                event = self._next(deadline)
                if event.get("method") != "turn/completed":
                    continue
                params = event["params"]
                if params["threadId"] != self.thread or params["turn"]["id"] != turn_id:
                    raise RuntimeError("Received a different Codex turn")
                if (
                    params["turn"]["status"] != "completed"
                    or self.wire.pending
                    or session.answer is None
                ):
                    raise RuntimeError(
                        "Codex turn ended without a complete provider response"
                    )
                self.previous = session.history[:]
                break
        finally:
            session.trace.append(
                {
                    "event": "codex_transport",
                    "version": VERSION,
                    "thread_id": self.thread,
                    "requests": self.wire.receipts,
                    "resume_mode": "same_thread" if continuing else "start_or_replay",
                }
            )


@contextlib.contextmanager
def codex_episode(*, post_responses=None):
    """Allocate one independent CLI thread per case/arm, releasing it on success or exception."""
    with contextlib.ExitStack() as resources:
        yield CodexEpisode(resources, post_responses)


def codex_cli(session):
    """Use a supplied episode owner, or one short-lived offline/credential-bound context."""
    if session.codex_engine is not None:
        session.codex_engine.run(session)
        return
    if session.actor_entry["id"] != "offline-scripted":
        raise ValueError(
            "Paid Codex dispatch requires an explicit codex_episode billing binding"
        )
    with codex_episode() as engine:
        engine.run(session)
