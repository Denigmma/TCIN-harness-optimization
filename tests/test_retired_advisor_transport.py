"""Check that old controller records can never re-enter the submission queue."""

import json
import sys

import pytest

from scripts import remote_advisor as controller


@pytest.fixture
def local_only(monkeypatch):
    """Fail before any subprocess, version upload or remote call is attempted."""

    def unexpected(*args, **kwargs):
        pytest.fail("The retired controller reached an execution path")

    monkeypatch.setattr(controller, "submit", unexpected)
    monkeypatch.setattr(controller, "kaggle", unexpected)
    monkeypatch.setattr(controller.subprocess, "Popen", unexpected)


@pytest.mark.parametrize("command", ["serve", "warm", "serve-batches"])
def test_retired_commands_stop_before_dispatch(
    tmp_path, monkeypatch, local_only, command
):
    monkeypatch.setattr(
        sys, "argv", ["controller", command, "--queue-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as error:
        controller.main()
    assert error.value.code == 2
    assert not (tmp_path / "current.json").exists()


@pytest.mark.parametrize(
    "phase", ["prepared", "submitting", "submitted", "connected", "collecting"]
)
@pytest.mark.parametrize("command", ["batch", "recover"])
def test_old_incomplete_queue_cannot_be_resumed(
    tmp_path, monkeypatch, local_only, command, phase
):
    marker = tmp_path / "current.json"
    record = {"mode": "warm", "session": "a" * 32, "version": 7, "phase": phase}
    marker.write_text(json.dumps(record))
    args = ["controller", command, "--queue-dir", str(tmp_path)]
    if command == "recover":
        args.extend(["--recover-version", "7"])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(RuntimeError, match="historical controller"):
        controller.main()
    assert json.loads(marker.read_bytes()) == record


@pytest.mark.parametrize("phase", ["complete", "failed"])
def test_finished_legacy_version_cannot_be_requeued(
    tmp_path, monkeypatch, local_only, phase
):
    marker = tmp_path / "current.json"
    marker.write_text(json.dumps({"mode": "warm", "phase": phase}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "controller",
            "recover",
            "--queue-dir",
            str(tmp_path),
            "--recover-version",
            "7",
        ],
    )
    with pytest.raises(SystemExit, match="No interrupted private file submission"):
        controller.main()
