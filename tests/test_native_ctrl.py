"""The native worker must never stop another program or share the database with a running Docker job."""
from desktop import native_ctrl


def test_only_our_own_processes_are_stopped(monkeypatch, tmp_path):
    killed = []
    monkeypatch.setattr(native_ctrl, "_database", lambda: tmp_path)
    (tmp_path / "native.json").write_text('{"api": 111, "worker": 222}')
    monkeypatch.setattr(native_ctrl.os, "kill", lambda pid, sig: killed.append(pid))
    commands = {111: "python -m uvicorn shadow.api:app", 222: "someone-else"}
    monkeypatch.setattr(native_ctrl.docker_ctrl, "_run_quick",
                        lambda argv, **kw: (0, commands[int(argv[2])] if not killed else "", ""))
    native_ctrl.stop_processes()
    assert killed == [111]


def test_a_running_docker_job_keeps_the_queue(monkeypatch):
    monkeypatch.setattr(native_ctrl, "running", lambda: False)
    monkeypatch.setattr(native_ctrl.docker_ctrl, "_api_get",
                        lambda path, **kw: (True, [{"status": "running"}], None))
    monkeypatch.setattr(native_ctrl, "_import_database", lambda: (_ for _ in ()).throw(AssertionError("moved")))
    started, reason = native_ctrl.start()
    assert not started and "running in Docker" in reason


def test_a_worker_that_ignores_the_stop_request_is_killed(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(native_ctrl, "_database", lambda: tmp_path)
    (tmp_path / "native.json").write_text('{"worker": 222}')
    monkeypatch.setattr(native_ctrl.os, "kill", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(native_ctrl.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(native_ctrl.docker_ctrl, "_run_quick", lambda argv, **kw: (0, "python -m shadow.jobs", ""))
    native_ctrl.stop_processes()
    assert sent == [native_ctrl.signal.SIGTERM, native_ctrl.signal.SIGKILL]
