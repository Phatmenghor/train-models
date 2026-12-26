"""Unit tests for desktop/docker_ctrl.py (fully mocked; zero network or Docker mutation)."""
from __future__ import annotations

import io
import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from desktop import docker_ctrl


@pytest.fixture(autouse=True)
def isolate_host_configuration(monkeypatch):
    monkeypatch.setattr(docker_ctrl.platform, "system", lambda: "Linux")
    monkeypatch.setattr(docker_ctrl, "_read_dotenv", lambda _path: {})
    for key in ("COMPOSE_PROJECT_NAME", "SHADOW_OFFLINE", "SHADOW_PORT", "SHADOW_API_URL", "SHADOW_API_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    docker_ctrl.clear_static_cache()
    yield
    docker_ctrl.clear_static_cache()


class _FakeCompleted:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class _FakePopen:
    def __init__(self, lines: list[str], returncode: int = 0):
        self.stdout = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
        self._returncode = returncode

    def wait(self) -> int:
        return self._returncode


# ---------------------------------------------------------------------------
# Allowlist validation & compose_action
# ---------------------------------------------------------------------------


def test_compose_action_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Action"):
        docker_ctrl.compose_action("exec", profile="cpu")
    with pytest.raises(ValueError, match="Action"):
        docker_ctrl.compose_action("up; rm -rf /", profile="cpu")
    with pytest.raises(ValueError, match="Profile"):
        docker_ctrl.compose_action("up", profile="prod")
    with pytest.raises(ValueError, match="Service"):
        docker_ctrl.compose_action("up", profile="cpu", service="malicious")


def test_compose_action_streams_and_redacts_secrets():
    captured_argv: list[list[str]] = []
    captured_kwargs: list[dict] = []

    def fake_popen(argv, **kwargs):
        captured_argv.append(argv)
        captured_kwargs.append(kwargs)
        return _FakePopen(
            [
                "Starting shadow-ai-studio-api-1 ... done",
                "SHADOW_API_TOKEN=supersecretvalue123",
                "Using hf_abcdefghijklmno123456",
            ],
            returncode=0,
        )

    streamed: list[str] = []
    with patch("desktop.docker_ctrl.subprocess.Popen", side_effect=fake_popen):
        res = docker_ctrl.compose_action("up", profile="cpu", service="api", on_line=streamed.append)

    assert res["ok"] is True
    assert res["returncode"] == 0
    assert res["elapsed_s"] >= 0.0
    assert captured_kwargs[0]["shell"] is False
    assert captured_argv[0][:6] == [
        "docker",
        "compose",
        "-f",
        str(docker_ctrl.COMPOSE_FILE),
        "--profile",
        "cpu",
    ]
    assert captured_argv[0][6:] == ["up", "-d", "api"]
    assert len(streamed) == 3
    assert "supersecretvalue123" not in res["output"]
    assert "hf_abcdefghijklmno123456" not in res["output"]
    assert "***REDACTED***" in res["output"]


# ---------------------------------------------------------------------------
# docker_status
# ---------------------------------------------------------------------------


def test_docker_status_when_available_and_running():
    ps_line = json.dumps({
        "Names": "shadow-ai-studio-api-1",
        "Image": "shadow-ai-studio:runtime",
        "Status": "Up 2 hours (healthy)",
        "State": "running",
        "Labels": "com.docker.compose.project=shadow-ai-studio,com.docker.compose.service=api",
        "Ports": "127.0.0.1:8600->8600/tcp",
    })

    def fake_run(argv, **kwargs):
        assert kwargs.get("shell") is False
        if argv[0] == "nvidia-smi":
            return _FakeCompleted(0, "NVIDIA GeForce RTX 4070, 560.81, 12288, 1024, 15, 48\n", "")
        if argv[:2] == ["docker", "--version"]:
            return _FakeCompleted(0, "Docker version 27.3.1, build ce12230\n", "")
        if argv[:3] == ["docker", "compose", "version"]:
            return _FakeCompleted(0, "Docker Compose version v2.29.7\n", "")
        if argv[:2] == ["docker", "info"]:
            return _FakeCompleted(0, "Server Version: 27.3.1\n", "")
        if argv[:2] == ["docker", "ps"]:
            return _FakeCompleted(0, ps_line + "\n", "")
        raise AssertionError(f"Unexpected command: {argv}")

    with patch("desktop.docker_ctrl.subprocess.run", side_effect=fake_run):
        status = docker_ctrl.docker_status()

    assert status["installed"] is True
    assert status["running"] is True
    assert "v2.29.7" in status["compose_version"]
    assert status["error"] is None
    assert len(status["containers"]) == 1
    assert status["containers"][0]["name"] == "shadow-ai-studio-api-1"
    assert status["containers"][0]["state"] == "running"
    assert status["containers"][0]["service"] == "api"
    assert status["gpu"]["available"] is True
    assert status["gpu"]["name"] == "NVIDIA GeForce RTX 4070"
    assert status["gpu"]["vram_total_mb"] == 12288.0


def test_docker_status_when_docker_missing():
    def fake_run(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    with patch("desktop.docker_ctrl.subprocess.run", side_effect=fake_run):
        status = docker_ctrl.docker_status()

    assert status["installed"] is False
    assert status["running"] is False
    assert status["containers"] == []
    assert status["gpu"]["available"] is False
    assert status["error"]
    assert "Docker Desktop" in status["instructions"]


def test_docker_status_when_daemon_stopped():
    def fake_run(argv, **kwargs):
        if argv[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        if argv[:2] == ["docker", "--version"]:
            return _FakeCompleted(0, "Docker version 27.3.1\n", "")
        if argv[:3] == ["docker", "compose", "version"]:
            return _FakeCompleted(0, "Docker Compose version v2.29.7\n", "")
        if argv[:2] == ["docker", "info"]:
            return _FakeCompleted(1, "", "Cannot connect to the Docker daemon")
        raise AssertionError(f"Unexpected command: {argv}")

    with patch("desktop.docker_ctrl.subprocess.run", side_effect=fake_run):
        status = docker_ctrl.docker_status()

    assert status["installed"] is True
    assert status["running"] is False
    assert "Cannot connect" in (status["error"] or "")
    assert "Start Docker Desktop" in status["instructions"]


# ---------------------------------------------------------------------------
# start_docker_desktop
# ---------------------------------------------------------------------------


def test_start_docker_desktop_windows_missing():
    with patch("desktop.docker_ctrl.platform.system", return_value="Windows"), \
         patch("desktop.docker_ctrl.Path.is_file", return_value=False):
        res = docker_ctrl.start_docker_desktop()
    assert res["ok"] is False
    assert "Docker Desktop.exe" in res["message"]


def test_start_docker_desktop_windows_launches():
    with patch("desktop.docker_ctrl.platform.system", return_value="Windows"), \
         patch("desktop.docker_ctrl.Path.is_file", return_value=True), \
         patch("desktop.docker_ctrl.subprocess.Popen") as mock_popen:
        res = docker_ctrl.start_docker_desktop()
    assert res["ok"] is True
    assert mock_popen.called


# ---------------------------------------------------------------------------
# run_setup_steps
# ---------------------------------------------------------------------------


def test_run_setup_steps_reports_10_structured_steps():
    ps_lines = "\n".join([
        json.dumps({"Names": "shadow-ai-studio-api-1", "Image": "shadow-ai-studio:runtime", "Status": "Up", "State": "running", "Ports": "8600", "Labels": "com.docker.compose.service=api"}),
        json.dumps({"Names": "shadow-ai-studio-worker-1", "Image": "shadow-ai-studio:training", "Status": "Up", "State": "running", "Ports": "", "Labels": "com.docker.compose.service=worker"}),
    ])

    def fake_run(argv, **kwargs):
        if argv[0] == "nvidia-smi":
            return _FakeCompleted(1, "", "nvidia-smi not found")
        if argv[:2] == ["docker", "--version"]:
            return _FakeCompleted(0, "Docker version 27.3.1\n", "")
        if argv[:3] == ["docker", "compose", "version"]:
            return _FakeCompleted(0, "Docker Compose version v2.29.7\n", "")
        if argv[:2] == ["docker", "info"]:
            return _FakeCompleted(0, "Server Version: 27.3.1\n", "")
        if argv[:2] == ["docker", "images"]:
            return _FakeCompleted(0, "shadow-ai-studio:runtime\nshadow-ai-studio:training\n", "")
        if argv[:2] == ["docker", "ps"]:
            return _FakeCompleted(0, ps_lines + "\n", "")
        raise AssertionError(f"Unexpected command: {argv}")

    def fake_api_get(path, timeout=5.0):
        if path == "/health":
            return True, {"status": "ok", "worker_alive": True, "offline": False}, None
        if path == "/models":
            return True, [{"id": "whisper-small", "installed": True}], None
        return False, None, "404"

    live_steps: list[dict] = []
    with patch("desktop.docker_ctrl.subprocess.run", side_effect=fake_run), \
         patch("desktop.docker_ctrl._api_get", side_effect=fake_api_get), \
         patch("desktop.docker_ctrl.subprocess.Popen") as mock_popen:
        steps = docker_ctrl.run_setup_steps(profile="cpu", on_step=live_steps.append)

    assert len(steps) == 10
    assert len(live_steps) == 10
    assert [s["index"] for s in steps] == list(range(1, 11))
    assert not mock_popen.called  # Services already running; no rebuild or unnecessary up
    for step in steps:
        assert set(step.keys()) == {"index", "name", "status", "detail", "elapsed_s"}
        assert step["status"] in {"ok", "warning", "failed", "skipped"}
        assert isinstance(step["elapsed_s"], float)
        assert step["elapsed_s"] >= 0.0
    assert steps[6]["status"] == "ok"  # Images present
    assert steps[7]["status"] == "ok"  # Services already running
    assert steps[8]["status"] == "ok"  # API healthy + worker heartbeat
    assert steps[9]["status"] == "ok"  # 1/1 catalog models installed


def test_run_setup_steps_rejects_invalid_profile():
    with pytest.raises(ValueError, match="profile"):
        docker_ctrl.run_setup_steps(profile="test")


# ---------------------------------------------------------------------------
# run_test_suite & safe_project_cleanup
# ---------------------------------------------------------------------------


def test_run_test_suite_parses_summary_and_streams():
    captured_argv: list[list[str]] = []

    def fake_popen(argv, **kwargs):
        captured_argv.append(argv)
        return _FakePopen(
            [
                "............................................................",
                "109 passed in 140.2s",
            ],
            returncode=0,
        )

    lines: list[str] = []
    with patch("desktop.docker_ctrl.subprocess.Popen", side_effect=fake_popen):
        res = docker_ctrl.run_test_suite(group="core", on_line=lines.append)

    assert res["ok"] is True
    assert res["group"] == "core"
    assert res["passed"] == 109
    assert res["failed"] == 0
    assert res["skipped"] == 0
    assert res["elapsed_s"] >= 0.0
    assert len(lines) == 2
    assert captured_argv[0] == [
        "docker",
        "compose",
        "-f",
        str(docker_ctrl.COMPOSE_FILE),
        "--profile",
        "test",
        "run",
        "--rm",
        "test",
        "python",
        "-m",
        "pytest",
        "tests/test_core.py",
        "-q",
    ]


def test_run_test_suite_parses_mixed_counts_and_rejects_invalid_group():
    with pytest.raises(ValueError, match="Test group"):
        docker_ctrl.run_test_suite(group="nonexistent")

    def fake_popen(argv, **kwargs):
        return _FakePopen(
            ["FAILED tests/test_core.py::test_x", "2 failed, 105 passed, 3 skipped in 45.10s"],
            returncode=1,
        )

    with patch("desktop.docker_ctrl.subprocess.Popen", side_effect=fake_popen):
        res = docker_ctrl.run_test_suite(group="all")

    assert res["ok"] is False
    assert res["passed"] == 105
    assert res["failed"] == 2
    assert res["skipped"] == 3


def test_safe_project_cleanup_is_strictly_scoped():
    captured_argv: list[list[str]] = []

    def fake_popen(argv, **kwargs):
        captured_argv.append(argv)
        return _FakePopen(["Total reclaimed space: 0B"], returncode=0)

    with patch("desktop.docker_ctrl.subprocess.Popen", side_effect=fake_popen):
        res = docker_ctrl.safe_project_cleanup()

    assert res["ok"] is True
    assert captured_argv[0] == [
        "docker",
        "image",
        "prune",
        "-f",
        "--filter",
        "dangling=true",
        "--filter",
        "label=com.docker.compose.project=shadow-ai-studio",
    ]


# ---------------------------------------------------------------------------
# desktop.proc hidden subprocess kwargs & lightweight docker_status caching
# ---------------------------------------------------------------------------


def test_hidden_subprocess_kwargs_windows_and_non_windows():
    from desktop.proc import hidden_subprocess_kwargs

    assert hidden_subprocess_kwargs("linux") == {}
    assert hidden_subprocess_kwargs("darwin") == {}

    win_kwargs = hidden_subprocess_kwargs("win32")
    assert win_kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    assert win_kwargs["creationflags"] == 0x08000000
    if hasattr(subprocess, "STARTUPINFO"):
        si = win_kwargs["startupinfo"]
        assert si.dwFlags & subprocess.STARTF_USESHOWWINDOW
        assert si.wShowWindow == subprocess.SW_HIDE


def test_docker_status_lightweight_uses_cache_and_single_subprocess():
    docker_ctrl.clear_static_cache()
    ps_line = json.dumps({
        "Names": "shadow-ai-studio-api-1",
        "Image": "shadow-ai-studio:runtime",
        "Status": "Up 10 minutes (healthy)",
        "State": "running",
        "Ports": "127.0.0.1:8600->8600/tcp",
    })
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        assert kwargs.get("shell") is False
        assert kwargs.get("stdin") == subprocess.DEVNULL
        if argv[0] == "nvidia-smi":
            return _FakeCompleted(0, "NVIDIA GeForce RTX 4070, 560.81, 12288, 1024, 15, 48\n", "")
        if argv[:2] == ["docker", "--version"]:
            return _FakeCompleted(0, "Docker version 27.3.1, build ce12230\n", "")
        if argv[:3] == ["docker", "compose", "version"]:
            return _FakeCompleted(0, "Docker Compose version v2.29.7\n", "")
        if argv[:2] == ["docker", "info"]:
            return _FakeCompleted(0, "Server Version: 27.3.1\n", "")
        if argv[:2] == ["docker", "ps"]:
            return _FakeCompleted(0, ps_line + "\n", "")
        raise AssertionError(f"Unexpected command: {argv}")

    with patch("desktop.docker_ctrl.subprocess.run", side_effect=fake_run):
        full_status = docker_ctrl.docker_status()
        assert len(calls) == 5

        calls.clear()
        light_status = docker_ctrl.docker_status(lightweight=True)

    assert len(calls) == 1
    assert calls[0][:2] == ["docker", "ps"]
    assert light_status["installed"] is True
    assert light_status["running"] is True
    assert light_status["docker_version"] == full_status["docker_version"]
    assert light_status["compose_version"] == full_status["compose_version"]
    assert light_status["gpu"] == full_status["gpu"]
    assert len(light_status["containers"]) == 1
    assert light_status["containers"][0]["name"] == "shadow-ai-studio-api-1"
