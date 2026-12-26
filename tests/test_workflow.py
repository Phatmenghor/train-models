"""Unit tests for desktop/workflow.py (GPU reconciliation & workflow readiness manager)."""
from __future__ import annotations

import json
from pathlib import Path

from desktop.workflow import VALID_STATUSES, build_workflow_state, reconcile_gpu_status


def _host_docker_with_1660_super() -> dict:
    return {
        "installed": True,
        "running": True,
        "docker_version": "Docker version 27.3.1",
        "compose_version": "Docker Compose version v2.29.7",
        "containers": [
            {"name": "shadow-ai-studio-api-1", "state": "running", "status": "Up 2 hours"},
            {"name": "shadow-ai-studio-worker-1", "state": "running", "status": "Up 2 hours"},
        ],
        "gpu": {
            "available": True,
            "name": "NVIDIA GeForce GTX 1660 SUPER",
            "driver": "560.94",
            "vram_total_mb": 6144.0,
            "vram_used_mb": 412.0,
            "utilization_pct": 5.0,
            "temp_c": 41.0,
            "gpus": [
                {
                    "name": "NVIDIA GeForce GTX 1660 SUPER",
                    "driver": "560.94",
                    "vram_total_mb": 6144.0,
                    "vram_used_mb": 412.0,
                    "utilization_pct": 5.0,
                    "temp_c": 41.0,
                }
            ],
            "error": None,
        },
        "error": None,
        "instructions": "",
    }


def _sample_installed_models() -> list[dict]:
    return [
        {
            "id": "asr-whisper-small",
            "component": "asr",
            "installed": True,
            "size_bytes": 484_000_000,
            "license": "MIT",
            "commercial_use": True,
            "format": "CTranslate2",
            "roles": ["pretrained", "production_candidate"],
        },
        {
            "id": "spk-diarization",
            "component": "speaker",
            "installed": True,
            "size_bytes": 120_000_000,
            "license": "MIT",
            "commercial_use": True,
            "format": "PyTorch",
            "roles": ["pretrained"],
        },
        {
            "id": "sep-spleeter",
            "component": "audio",
            "installed": True,
            "size_bytes": 95_000_000,
            "license": "MIT",
            "commercial_use": True,
            "format": "ONNX",
            "roles": ["pretrained"],
        },
        {
            "id": "mt-nllb-600m",
            "component": "translate",
            "installed": True,
            "size_bytes": 620_000_000,
            "license": "CC-BY-NC-4.0",
            "commercial_use": False,
            "format": "CTranslate2",
            "roles": ["pretrained", "optimized"],
        },
        {
            "id": "tts-khm-female-vits",
            "component": "voice",
            "installed": True,
            "size_bytes": 115_000_000,
            "license": "CC-BY-4.0",
            "commercial_use": True,
            "format": "PyTorch",
            "roles": ["pretrained"],
        },
    ]


def test_reconcile_gpu_host_present_worker_cpu() -> None:
    api_hw = {"hardware": {"os": "Linux", "cpu_cores": 16, "ram_total_gb": 31.93, "gpus": []}}
    api_usage = {"cpu_percent": 12.0, "ram_used_gb": 4.2, "gpus": [], "disk_free_gb": 120.5}
    host_docker = _host_docker_with_1660_super()

    gpu = reconcile_gpu_status(api_hw, api_usage, host_docker)

    assert gpu["physical_gpu"] == "NVIDIA GeForce GTX 1660 SUPER"
    assert gpu["vram_total_mb"] == 6144
    assert gpu["vram_used_mb"] == 412
    assert gpu["gpu_util"] == 5.0
    assert gpu["gpu_temp"] == 41.0
    assert gpu["driver"] == "560.94"
    assert gpu["worker_device"] == "cpu"
    assert gpu["gpu_runtime_status"] == "pending"
    assert gpu["headline"] == "GTX 1660 SUPER (6 GB)"
    assert gpu["detail"] == "Worker: CPU · GPU Runtime: Pending · Driver 560.94"
    assert "No NVIDIA GPU detected" not in gpu["headline"]
    assert "No NVIDIA GPU detected" not in gpu["detail"]


def test_reconcile_gpu_worker_cuda_active() -> None:
    api_hw = {
        "hardware": {
            "gpus": [
                {
                    "name": "NVIDIA GeForce GTX 1660 SUPER",
                    "vram_total_mb": 6144,
                    "vram_used_mb": 1820,
                    "utilization": 64.0,
                    "temp_c": 58.0,
                }
            ]
        }
    }
    api_usage = {
        "gpus": [
            {
                "name": "NVIDIA GeForce GTX 1660 SUPER",
                "vram_total_mb": 6144,
                "vram_used_mb": 1820,
                "utilization": 64.0,
                "temp_c": 58.0,
            }
        ]
    }
    gpu = reconcile_gpu_status(api_hw, api_usage, _host_docker_with_1660_super())

    assert gpu["worker_device"] == "cuda"
    assert gpu["gpu_runtime_status"] == "active"
    assert gpu["vram_used_mb"] == 1820
    assert gpu["gpu_util"] == 64.0
    assert gpu["detail"] == "Worker: CUDA · GPU Runtime: Active · Driver 560.94"


def test_reconcile_gpu_unavailable() -> None:
    gpu = reconcile_gpu_status(
        {"hardware": {"gpus": []}},
        {"gpus": []},
        {"installed": True, "running": True, "gpu": {"available": False, "name": None, "gpus": []}},
    )
    assert gpu["physical_gpu"] is None
    assert gpu["worker_device"] == "cpu"
    assert gpu["gpu_runtime_status"] == "unavailable"
    assert gpu["headline"] == "Unavailable"
    assert gpu["detail"] == "Worker: CPU · GPU Runtime: Unavailable"


def test_workflow_state_10_groups_honest_progress_and_temp_artifacts(tmp_path: Path) -> None:
    # Populate realistic temporary project artifacts
    (tmp_path / "reports" / "final").mkdir(parents=True)
    (tmp_path / "reports" / "final" / "summary.json").write_text(
        json.dumps({
            "date": "2026-12-26",
            "tests": {"docker_pytest_passed": 135, "docker_pytest_failed": 0},
            "models": {"vits_onnx_mb": 108.99},
        }),
        encoding="utf-8",
    )

    # AI model evaluation reports
    reports_dir = tmp_path / "data" / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "asr_eval.jsonl").write_text(
        json.dumps({"model": "asr-whisper-small", "compute_type": "int8", "cer_percent": 6.67, "rtf": 0.457, "seconds": 64.18}) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "component_eval.jsonl").write_text(
        "\n".join([
            json.dumps({"model": "spk-diarization", "test": "speaker", "cases": [{"true_speakers": 2}]}),
            json.dumps({"model": "sep-spleeter", "test": "audio", "dialogue_si_sdr_db": 10.74, "rtf": 0.157}),
            json.dumps({"model": "mt-nllb-600m", "test": "translate", "compute_type": "int8", "chrf": 38.84, "lines_per_second": 0.41}),
            json.dumps({"model": "tts-khm-female-vits", "test": "voice", "rtf": 0.366}),
        ]) + "\n",
        encoding="utf-8",
    )

    # Completed 30s & 2m real movie outputs + extracted 5m clip (pending)
    out_30s = tmp_path / "data" / "outputs" / "spring_30s_offline"
    out_30s.mkdir(parents=True)
    (out_30s / "movie_khmer.mp4").write_bytes(b"mp4")
    (out_30s / "quality_report.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (out_30s / "processing_report.json").write_text(
        json.dumps({"media_seconds": 30.03, "processing_seconds": 76.79, "real_time_factor": 2.557}),
        encoding="utf-8",
    )

    out_120s = tmp_path / "data" / "outputs" / "spring_120s_offline"
    out_120s.mkdir(parents=True)
    (out_120s / "quality_report.json").write_text('{"problems":[]}')
    (out_120s / "movie_khmer.mp4").write_bytes(b"mp4")
    (out_120s / "processing_report.json").write_text(
        json.dumps({"media_seconds": 120.0, "processing_seconds": 295.4, "real_time_factor": 2.46}),
        encoding="utf-8",
    )

    clips_dir = tmp_path / "data" / "inputs" / "test_media" / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "spring_300s.mp4").write_bytes(b"clip")

    # VITS ONNX + export packages
    onnx_dir = tmp_path / "data" / "outputs" / "verification" / "tts-mms-khm-onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "model.onnx").write_bytes(b"x" * 1024)

    pkg_dir = tmp_path / "data" / "outputs" / "packages"
    pkg_dir.mkdir(parents=True)
    for name in (
        "shadow-asr-whisper.zip",
        "shadow-speaker-diar.zip",
        "shadow-audio-spleeter.zip",
        "shadow-translate-nllb.zip",
        "shadow-voice-vits.zip",
        "shadow-bundle-lite.zip",
    ):
        (pkg_dir / name).write_bytes(b"zipdata")

    state = build_workflow_state(
        health={"status": "ok", "worker_alive": True, "offline": True},
        hardware={"hardware": {"os": "Windows 10", "cpu_cores": 16, "ram_total_gb": 31.93, "gpus": []}},
        usage={"cpu_percent": 15.0, "ram_used_gb": 5.0, "disk_free_gb": 85.0, "gpus": []},
        models=_sample_installed_models(),
        datasets=[{"id": "ntrex128-zh-km"}, {"id": "fleurs-cmn-smoke"}],
        jobs=[],
        docker_info=_host_docker_with_1660_super(),
        project_root=tmp_path,
    )

    # All 10 groups present and schema-valid
    assert len(state["groups"]) == 10
    assert [g["no"] for g in state["groups"]] == ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
    required_keys = {"id", "no", "title", "status", "required", "progress", "activity", "result", "duration", "action_key"}
    for g in state["groups"]:
        assert required_keys.issubset(g.keys())
        assert g["status"] in VALID_STATUSES
        for s in g["steps"]:
            assert required_keys.issubset(s.keys())
            assert s["status"] in VALID_STATUSES

    # Honest progress: NEVER fake 100% while training/commercial datasets/human review/5m clip are incomplete
    assert 0 < state["overall_progress"] < 100
    assert state["counts"]["blocked"] >= 4  # 2 commercial datasets + 2 required training tasks
    assert state["counts"]["requires_review"] >= 1  # native Khmer human evaluation

    # 5 separate readiness flags
    assert state["environment_ready"] is True
    assert state["models_ready"] is True
    assert state["testing_ready"] is True
    assert state["training_ready"] is False
    assert state["export_ready"] is True
    commercial = next(d for d in state["readiness_dimensions"] if d["id"] == "commercial")
    assert commercial["status"] == "blocked"
    assert state["readiness"]["training_ready"] is False

    # Real movie testing accuracy (30s & 2m completed with RTF, 5m clip pending, full movie blocked)
    movie_steps = {s["id"]: s for s in state["groups"][5]["steps"]}
    assert movie_steps["06_movie_30s"]["status"] == "completed"
    assert "2.56" in movie_steps["06_movie_30s"]["result"]
    assert movie_steps["06_movie_30s"]["duration"] == "76.8s"
    assert movie_steps["06_movie_2m"]["status"] == "completed"
    assert movie_steps["06_movie_5m"]["status"] == "pending"
    assert "spring_300s.mp4" in movie_steps["06_movie_5m"]["result"]
    assert movie_steps["06_movie_full"]["status"] == "blocked"

    # Headline and next action
    assert state["headline_status"] == "Ready for CPU testing · GPU runtime pending"
    assert state["next_action"]["key"] == "test_movie"
    assert "5m" in state["next_action"]["label"]


def test_next_action_progression(tmp_path: Path) -> None:
    # 1. Environment not ready -> setup
    s1 = build_workflow_state(health={}, hardware={}, usage={}, models=[], datasets=[], jobs=[], project_root=tmp_path)
    assert s1["environment_ready"] is False
    assert s1["next_action"]["key"] == "setup"

    # 2. Environment ready, models missing -> download_models
    s2 = build_workflow_state(
        health={"status": "ok", "worker_alive": True},
        hardware={"hardware": {"cpu_cores": 8, "ram_total_gb": 16.0}},
        usage={"disk_free_gb": 50.0},
        models=[],
        datasets=[],
        jobs=[],
        docker_info={"installed": True, "running": True, "containers": [], "gpu": {"available": False}},
        project_root=tmp_path,
    )
    assert s2["environment_ready"] is True
    assert s2["models_ready"] is False
    assert s2["next_action"]["key"] == "download_models"

    # 3. Environment + models ready, pytest not run -> run_tests
    s3 = build_workflow_state(
        health={"status": "ok", "worker_alive": True},
        hardware={"hardware": {"cpu_cores": 8, "ram_total_gb": 16.0}},
        usage={"disk_free_gb": 50.0},
        models=_sample_installed_models(),
        datasets=[{"id": "smoke-zh-km"}],
        jobs=[],
        docker_info=_host_docker_with_1660_super(),
        project_root=tmp_path,
    )
    assert s3["next_action"]["key"] == "run_tests"


def test_recovery_artifact_validation_and_retry_selection(tmp_path):
    from desktop.workflow import _classify_movie_tier, latest_output
    assert _classify_movie_tier("spring-15min.webm") == "06_movie_15m"
    assert _classify_movie_tier("spring_15min_clip_300s.mp4") == "06_movie_5m"
    out = tmp_path / "data" / "outputs" / "spring-30s"
    out.mkdir(parents=True)
    (out / "processing_report.json").write_text('{"media_seconds":30}')
    def status():
        return build_workflow_state(project_root=tmp_path)["groups"][5]["steps"][0]["status"]
    assert status() == "pending"
    (out / "movie_khmer.mp4").write_bytes(b"test fixture")
    (out / "quality_report.json").write_text('{"problems":["cut off"]}')
    assert status() == "requires_review"
    for i in (2, 10):
        (out / f"movie_khmer ({i}).mp4").write_bytes(b"test fixture")
        (out / f"quality_report ({i}).json").write_text('{"problems":[]}')
    assert latest_output(out, "movie_khmer.mp4").name == "movie_khmer (10).mp4"
    assert status() == "completed"


def test_recovery_smoke_cannot_approve_training_or_corpus(tmp_path):
    report = tmp_path / "reports" / "recovery"
    report.mkdir(parents=True)
    (report / "training.json").write_text('{"verified":true,"detail":"mechanical only"}')
    state = build_workflow_state(
        project_root=tmp_path,
        datasets=[{"id": "commercial-train-khm-speech", "commercial_use": True, "rows": 2000, "evaluation_only": True}],
        jobs=[{"type": "train", "status": "completed", "params": {"task": "translate", "dataset": "smoke"}}],
    )
    assert state["readiness"]["training_framework_verified"]
    assert not state["readiness"]["training_completed"]
    assert not state["readiness"]["datasets_ready"]
    assert all(step["status"] == "blocked" for step in state["groups"][2]["steps"][1:])


def test_recovery_active_job_and_retry_movie(tmp_path):
    from desktop.dashboard_single import _latest_movie
    jobs = [
        {"id": "a", "status": "running", "type": "movie", "params": {"input": "spring-15min.webm"}},
        {"id": "b", "status": "completed", "type": "movie", "result": {"outputs": ["outputs/b/movie_khmer (2).mp4"]}},
    ]
    state = build_workflow_state(project_root=tmp_path, jobs=jobs)
    assert state["next_action"]["key"] == "open_jobs"
    movie_steps = state["groups"][5]["steps"]
    assert [s["id"] for s in movie_steps if s["status"] == "running"] == ["06_movie_15m"]
    assert _latest_movie(jobs)["id"] == "b"


def test_movie_review_matches_render_and_surfaces_warnings(tmp_path):
    out = tmp_path / "data" / "outputs" / "spring-30s"
    out.mkdir(parents=True)
    (out / "processing_report.json").write_text('{"media_seconds":30}')
    (out / "movie_khmer.mp4").write_bytes(b"fixture")

    def step():
        return build_workflow_state(project_root=tmp_path)["groups"][5]["steps"][0]

    assert step()["status"] == "requires_review"
    report = out / "quality_report.json"
    for field in ("delayed_lines", "early_lines", "timing_overruns", "flagged_translation",
                  "flagged_transcription", "missing_speech", "cut_off_lines", "voice_mismatches"):
        report.write_text(json.dumps({"problems": [], field: {"175": 3.24}}))
        assert step()["status"] == "requires_review"
        assert "#175" in step()["result"]
    (out / "quality_report (2).json").write_text('{"problems":[]}')
    assert step()["status"] == "requires_review"
    (out / "movie_khmer (2).mp4").write_bytes(b"new fixture")
    assert step()["status"] == "completed"


def test_readiness_snapshot_separates_processing_and_quality(tmp_path):
    from desktop.workflow import build_workflow_snapshot

    data = tmp_path / "data"
    qualities = {
        30: {"delayed_lines": {"1": 0.4, "2": 0.5}, "early_lines": {"3": -0.8}, "timing_overruns": [4]},
        120: {"delayed_lines": {"1": 0.7}, "accelerated_lines": [1, 2], "flagged_translation": {"5": ["flag"]}},
        300: {"flagged_translation": {"1": ["a", "b"]}, "flagged_transcription": {"2": ["a"], "3": ["b"]}},
        900: {},
        1800: {"delayed_lines": dict.fromkeys(range(20), 0.7)},
    }
    for seconds, quality in qualities.items():
        folder = data / "outputs" / f"spring-{seconds}s"
        folder.mkdir(parents=True)
        (folder / "movie_khmer.mp4").write_bytes(b"fixture")
        (folder / "processing_report.json").write_text(json.dumps({"media_seconds": seconds}))
        (folder / "quality_report.json").write_text(json.dumps({"problems": [], **quality}))

    reports = data / "reports"
    reports.mkdir()
    (reports / "pytest.json").write_text('{"ok": true, "passed": 42, "failed": 0}')
    (reports / "training_smoke.json").write_text('{"verified": true}')
    (reports / "human_review.json").write_text('{"approved": "true", "reviewer": "Reviewer"}')

    def snapshot():
        return build_workflow_snapshot(
            project_root=tmp_path, health={"status": "ok", "offline_inference": True, "worker_alive": True},
        )

    state = snapshot()
    assert state["movie_summary"] == {
        "processing_completed": 4, "processing_total": 4,
        "quality_clean": 1, "quality_requires_review": 3, "quality_pending": 0,
        "total_delayed": 3, "total_early": 1, "total_overruns": 1, "total_accelerated": 2,
        "total_flagged_translation": 2, "total_flagged_transcription": 2, "human_approval": "pending",
    }
    assert [step["status"] for step in state["groups"][5]["steps"][:4]] == [
        "requires_review", "requires_review", "requires_review", "completed",
    ]
    dimensions = {d["id"]: d for d in state["readiness_dimensions"]}
    assert list(dimensions) == [
        "engineering", "runtime", "processing", "automated_quality", "human_quality", "training", "commercial",
    ]
    assert all(set(d) == {"id", "title", "title_km", "status", "summary", "detail", "action_key"}
               for d in dimensions.values())
    assert {key: d["status"] for key, d in dimensions.items()} == {
        "engineering": "completed", "runtime": "completed", "processing": "completed",
        "automated_quality": "requires_review", "human_quality": "pending",
        "training": "blocked", "commercial": "blocked",
    }
    assert dimensions["processing"]["summary"] == "4/4 completed"
    assert dimensions["automated_quality"]["summary"] == "3 requires review"
    assert "3 delayed · 1 early · 1 overruns" in dimensions["automated_quality"]["detail"]
    assert "Offline inference" in dimensions["runtime"]["detail"]
    assert dimensions["training"]["summary"] == "Framework smoke verified"
    (reports / "human_review.json").write_text('{"approved": true, "reviewer": "Reviewer"}')
    approved = snapshot()
    assert approved["movie_summary"]["human_approval"] == "approved"
    assert approved["readiness_dimensions"][4]["status"] == "approved"


def test_movie_summary_uses_latest_render_and_matching_processing_report(tmp_path):
    out = tmp_path / "data" / "outputs" / "spring-30s"
    out.mkdir(parents=True)
    (out / "movie_khmer.mp4").write_bytes(b"first fixture")
    (out / "processing_report.json").write_text('{"media_seconds":30}')
    (out / "quality_report.json").write_text('{"delayed_lines":{"1":0.5}}')
    (out / "movie_khmer (2).mp4").write_bytes(b"retry fixture")
    (out / "quality_report (2).json").write_text('{"problems":[],"early_lines":{"1":-0.5}}')

    def summary():
        return build_workflow_state(project_root=tmp_path)["movie_summary"]

    pending = summary()
    assert pending["processing_completed"] == 0
    assert pending["quality_requires_review"] == 1
    assert pending["quality_pending"] == 3
    assert pending["total_delayed"] == 0
    assert pending["total_early"] == 1

    (out / "processing_report (2).json").write_text('{"media_seconds":30}')
    assert summary()["processing_completed"] == 1
    (out / "movie_khmer (2).mp4").rename(out / "movie_khmer (2).mkv")
    assert summary()["processing_completed"] == 0
    assert summary()["total_early"] == 1
