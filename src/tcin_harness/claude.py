"""Orchestrate the real Claude Agent SDK over an isolated, credential-free client."""

import hmac
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .actors import FixtureActor
from .claude_chat import ClaudeChatWire
from .claude_wire import PREFIX, ClaudeWire, compact
from .runtime import TurnBudgetExceeded


def native_block(part):
    """Translate a validated pilot attachment into the native Messages content type."""
    if part["type"] == "text":
        return part
    header, data = part["image_url"]["url"].split(",", 1)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": header.removeprefix("data:").removesuffix(";base64"),
            "data": data,
        },
    }


def sdk_prompt(history):
    """Replay observable prior roles and tool results, preserving earlier attached images."""
    blocks = []
    for msg in history[1:-1]:
        # The shared history uses canonical names. Replay assistant calls in the
        # same namespace as the actual SDK catalogue without changing stored state.
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            calls = []
            for call in msg["tool_calls"]:
                fn = call["function"]
                name = PREFIX + fn["name"].removeprefix(PREFIX)
                calls.append({**call, "function": {**fn, "name": name}})
            msg = {**msg, "tool_calls": calls}
        content = msg.get("content")
        if msg["role"] == "user" and isinstance(content, list):
            blocks.append(
                {"type": "text", "text": "Earlier user message and attachments:"}
            )
            blocks.extend(native_block(part) for part in content)
        else:
            blocks.append(
                {
                    "type": "text",
                    "text": "Earlier conversation event (JSON):\n"
                    + json.dumps(msg, ensure_ascii=False),
                }
            )
    content = history[-1]["content"]
    if isinstance(content, str):
        blocks.append({"type": "text", "text": content})
    else:
        blocks.extend(native_block(part) for part in content)
    return blocks


def handler(wire, nonce):
    """Serve the model endpoint and benchmark-only tool callbacks."""
    lock = threading.Lock()

    class Endpoint(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, *_):
            pass

        def do_POST(self):
            path = urlsplit(self.path).path
            token = self.headers.get("Authorization", "").removeprefix(
                "Bearer "
            ) or self.headers.get("x-api-key", "")
            if not hmac.compare_digest(token, nonce):
                self.send_error(403)
                return
            with lock:
                wire.routes[path] += 1
                if path not in ("/v1/messages", "/tcin/tool"):
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 32 * 1024 * 1024:
                        raise ValueError("Invalid request length")
                    body = json.loads(self.rfile.read(size))
                    if path == "/tcin/tool":
                        output, kind = wire.tool(body), "application/json"
                    else:
                        output = wire.decide(body, size)
                        kind = (
                            "text/event-stream"
                            if body.get("stream")
                            else "application/json"
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(output)))
                    self.end_headers()
                    self.wfile.write(output)
                except (BrokenPipeError, ConnectionResetError):
                    if wire.error is None:
                        wire.error = RuntimeError(
                            "Claude client interrupted a delivered request"
                        )
                except Exception as exc:  # noqa: BLE001 -- preserve the exact arm failure for its runner
                    if wire.error is None:
                        wire.error = exc
                    blob = compact(
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": "Benchmark request rejected",
                            },
                        }
                    )
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

    return Endpoint


def claude_sdk(session):
    """Run one official SDK process in a clean directory with the bounded loopback gateway."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        sdk_version = version("claude-agent-sdk")
    except PackageNotFoundError as error:
        raise RuntimeError("Install the project's claude extra first") from error
    if sdk_version != "0.2.189":
        raise RuntimeError("Install the project's pinned claude optional dependency")
    prompt = sdk_prompt(session.history)
    bridge = session.actor is not None and not isinstance(session.actor, FixtureActor)
    wire = ClaudeChatWire(session, prompt) if bridge else ClaudeWire(session)
    nonce = secrets.token_urlsafe(32)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(wire, nonce)) as server:
        # A delayed provider response must settle before the episode can return.
        server.daemon_threads = False
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="tcin-claude-") as directory:
                private = Path(directory)
                cwd = private / "work"
                cwd.mkdir()
                wire.cwd = cwd.resolve()
                home = private / "home"
                home.mkdir()
                env = {
                    "PATH": os.defpath,
                    "HOME": str(home),
                    "TMPDIR": directory,
                    "LC_ALL": "C",
                    "PYTHONUTF8": "1",
                    "NO_PROXY": "127.0.0.1,localhost",
                    "PYTHONNOUSERSITE": "1",
                }
                payload = {
                    "endpoint": f"http://127.0.0.1:{server.server_port}",
                    "nonce": nonce,
                    "max_turns": wire.limit,
                    "model": wire.model,
                    "disable_cli_thinking": wire.offline or bridge,
                    "schemas": session.schemas,
                    "system": session.history[0]["content"],
                    "prompt": prompt,
                }
                with subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("claude_worker.py"))],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=cwd,
                    start_new_session=True,
                ) as proc:
                    try:
                        stdout, _ = proc.communicate(
                            input=compact(payload), timeout=3600 if bridge else 600
                        )
                    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                        # Stop only this isolated worker group, including its bundled CLI.
                        wire.error = exc
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.communicate()
                        raise
                if wire.error:
                    raise wire.error
                if proc.returncode:
                    raise RuntimeError(
                        "Claude SDK worker failed before completing the decision"
                    )
                result = json.loads(stdout)
                if result["subtype"] == "error_max_turns":
                    raise TurnBudgetExceeded("Claude Code exhausted its turn budget")
                if (
                    result["is_error"]
                    or result["subtype"] != "success"
                    or session.answer is None
                ):
                    raise RuntimeError(
                        "Claude Code did not return a successful final response"
                    )
                if not bridge:
                    session.metrics["sdk_reported_cost_usd"] = result["sdk_estimate"]
                session.metrics["sdk_reported_turns"] = result["turns"]
        finally:
            session.trace.append(
                {
                    "event": "claude_wire",
                    "routes": dict(wire.routes),
                    "requests": wire.reqs,
                    "offline": wire.offline,
                    "transport": "budgeted-chat" if bridge else "messages",
                    "sdk": "0.2.189",
                }
            )
            server.shutdown()
            thread.join()
