"""Single-Page Unified Dashboard and ResultReviewDialog for Shadow AI Studio."""
from __future__ import annotations

import json
import re
import os
from functools import lru_cache
import time
from collections import deque
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop import apple_hardware, workflow
from desktop import workflow
from desktop.docker_ctrl import local_data_root
from desktop.i18n import language, tr
from desktop.theme import ACCENTS, COLORS, STATE_COLORS, breakable, redact_secrets, state_color
from desktop.widgets import ChoiceBox, LogViewer, MetricCard, ResultView, button, show, when

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_STORAGE_KEYS = ("models", "datasets", "checkpoints", "outputs", "cache")
_DOCKER_POLL_INTERVAL_S = 60.0

_TOOL_MENU_ITEMS: tuple[tuple[str, str], ...] = (
    ("models", "models"),
    ("gemini", "gemini"),
    ("datasets", "datasets"),
    ("translation", "translation"),
    ("voice", "voice"),
    ("asr", "asr"),
    ("speaker", "speaker"),
    ("audio", "audio"),
    ("evaluation", "evaluation"),
    ("optimization", "optimization"),
    ("benchmarks", "benchmarks"),
    ("reports", "reports"),
    ("jobs", "jobs"),
)

_STATUS_COLORS_EXTRA = {
    **STATE_COLORS,
    "blocked": "#e5636b",
    "requires_review": "#e5a33d",
    "needs_review": "#e5a33d",
    "optional": "#8b93a5",
    "skipped": "#8b93a5",
    "not_started": "#8b93a5",
    "in_progress": "#a78bfa",
    "passed": "#4cc38a",
    "approved": "#4cc38a",
    "partial": "#e5a33d",
}


def _status_color(status: str | None) -> str:
    if not status:
        return COLORS["text_muted"]
    norm = str(status).strip().lower()
    return _STATUS_COLORS_EXTRA.get(norm) or state_color(norm) or COLORS["text_muted"]


def _import_docker_ctrl():
    try:
        from desktop import docker_ctrl
        return docker_ctrl
    except ImportError:
        return None


def _data_root() -> Path:
    return local_data_root()


def _outputs_root() -> Path:
    return _data_root() / "outputs"


def _format_storage_bytes(num_bytes: int | float) -> str:
    value = float(num_bytes)
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.1f} GB"
    if value >= 1024 ** 2:
        mb = value / (1024 ** 2)
        return f"{mb:.1f} MB" if mb < 10 else f"{mb:.0f} MB"
    if value >= 1024:
        return f"{value / 1024:.0f} KB"
    return f"{int(value)} B"


def _format_storage_summary(storage: object, limit: int = 2) -> str:
    if not isinstance(storage, dict):
        return ""
    items = [
        (key, float(storage[key]))
        for key in _STORAGE_KEYS
        if isinstance(storage.get(key), (int, float)) and not isinstance(storage.get(key), bool) and storage[key] > 0
    ]
    if not items:
        return ""
    items.sort(key=lambda pair: pair[1], reverse=True)
    return " · ".join(f"{tr(f'storage_{key}')} {_format_storage_bytes(size)}" for key, size in items[:limit])


@lru_cache(maxsize=1)
def _nvml():
    """Keep one NVML session for the desktop lifetime, including language changes."""
    import atexit
    import ctypes
    if os.name != "nt":
        return None
    try:
        lib = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
        if lib.nvmlInit_v2() == 0:
            atexit.register(lib.nvmlShutdown)
            return lib
    except (AttributeError, OSError):
        pass
    return None


def _gpu_sample():
    """Sample GPU 0 via the driver, without launching nvidia-smi in the refresh loop."""
    if apple_hardware.is_apple_silicon():
        return apple_hardware.gpu_sample()
    import ctypes as c
    lib = _nvml()
    if not lib:
        return {}
    gpu = c.c_void_p()
    sample = {}
    try:
        if lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)):
            return {}
        usage, memory, temp = (c.c_uint * 2)(), (c.c_ulonglong * 3)(), c.c_uint()
        if lib.nvmlDeviceGetUtilizationRates(gpu, c.byref(usage)) == 0:
            sample["utilization_pct"] = usage[0]
        if lib.nvmlDeviceGetMemoryInfo(gpu, c.byref(memory)) == 0:
            sample["vram_used_mb"] = memory[2] / 2**20
        if lib.nvmlDeviceGetTemperature(gpu, 0, c.byref(temp)) == 0:
            sample["temp_c"] = temp.value
    except (OSError, AttributeError):
        return {}
    return sample


def reconcile_gpu_status(usage=None, docker_info=None, hardware=None, health=None):
    info = dict(docker_info or {})
    gpu = dict(info.get("gpu") or {})
    gpu.setdefault("vram_total_mb", gpu.get("memory_mb"))
    info["gpu"] = gpu
    state = workflow.reconcile_gpu_status(hardware, usage, info)
    mode = "gpu" if state["worker_device"] == "cuda" else ("apple" if state["worker_device"] == "apple" else "cpu")
    if gpu.get("vendor") == "apple":
        native_apple = state["worker_device"] == "apple"
        detail = ["Worker: Native Apple Silicon" if native_apple else tr("docker_cpu_worker")]
        utilization = gpu.get("utilization_pct")
        if utilization is not None:
            detail.append(f"{tr('gpu_host_load')} {utilization:.0f}%")
        shared = gpu.get("shared_memory_mb")
        if shared is not None:
            detail.append(f"{tr('gpu_shared_memory')} {shared:.0f} MiB")
        cores = gpu.get("cores")
        value = f"{gpu['name']} · {cores}" if cores else gpu["name"]
        if cores:
            value += tr("gpu_core_suffix")
        return {"value": value, "detail": " · ".join(detail), "sample": utilization,
                "worker_mode": "apple" if native_apple else "cpu"}
    detail = ["Worker: Native Apple Silicon" if mode == "apple" else f"Worker: {mode.upper()}"]
    if state["gpu_util"] is not None:
        detail.append(f"{state['gpu_util']:.0f}%")
    if state["vram_used_mb"] is not None:
        detail.append(f"{state['vram_used_mb'] / 1024:.1f} GB")
    if state["gpu_temp"] is not None:
        detail.append(f"{state['gpu_temp']:.0f} °C")
    return {"value": state["headline"] if state["physical_gpu"] else None, "detail": " · ".join(detail),
            "sample": state["gpu_util"], "worker_mode": mode}


def _discover_movie_outputs(outputs_root: Path | None = None) -> list[Path]:
    root = outputs_root or _outputs_root()
    if not root.is_dir():
        return []
    found: list[Path] = []
    try:
        for child in root.iterdir():
            if not child.is_dir():
                continue
            markers = (
                child / "processing_report.json",
                child / "quality_report.json",
                child / "translation.json",
            )
            if workflow.latest_movie_output(child) is not None or any(m.is_file() for m in markers):
                found.append(child)
    except OSError:
        return []
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found


_KHMER_TASKS = {
    "01_physical_gpu": "ក្រាហ្វិកកាត",
    "01_storage": "ទំហំផ្ទុកទិន្នន័យ",
    "01_api_health": "ស្ថានភាព API",
    "01_worker_heartbeat": "ស្ថានភាព Worker",
    "03_eval_datasets": "សំណុំទិន្នន័យសាកល្បង",
    "03_commercial_dialogue": "សន្ទនាចិនទៅខ្មែរសម្រាប់ពាណិជ្ជកម្ម",
    "03_commercial_voice": "សំឡេងខ្មែរសម្រាប់ពាណិជ្ជកម្ម",
    "04_pytest_suite": "ការសាកល្បងស្វ័យប្រវត្តិ (pytest)",
    "06_movie_30s": "ភាពយន្ត ៣០ វិនាទី",
    "06_movie_2m": "ភាពយន្ត ២ នាទី",
    "06_movie_5m": "ភាពយន្ត ៥ នាទី",
    "06_movie_15m": "ភាពយន្ត ១៥ នាទី",
    "06_movie_full": "ភាពយន្តពេញ ឬភាពយន្តទំនើប",
    "07_framework": "តេស្តប្រព័ន្ធបណ្តុះបណ្តាល",
    "07_train_translate": "បណ្តុះបណ្តាលម៉ូដែលបកប្រែ",
    "07_train_voice": "បណ្តុះបណ្តាលម៉ូដែលសំឡេង",
    "09_auto_quality": "ពិនិត្យគុណភាពស្វ័យប្រវត្តិ",
    "09_human_review": "ការវាយតម្លៃដោយអ្នកនិយាយភាសាខ្មែរ",
    "10_component_packages": "កញ្ចប់ម៉ូដែល",
}


def _localized_detail(text):
    if language() != "km":
        return text
    for original, translated in (
        ("Check speech and timing before approval", "ពិនិត្យសំឡេង និងពេលវេលាមុនអនុម័ត"),
        ("Ask a native Khmer speaker to review the dub", "សូមឱ្យអ្នកនិយាយភាសាខ្មែរពិនិត្យសំឡេង"),
        ("Environment setup required", "សូមដំឡើងបរិស្ថាន"),
        ("Import an authorized modern Mandarin film to test longer durations.", "នាំចូលភាពយន្តចិនទំនើបដែលមានការអនុញ្ញាត"),
        ("some lines have no speech", "ឃ្លាខ្លះគ្មានសំឡេង"),
        ("speech is cut off at the end of the recording", "សំឡេងត្រូវបានកាត់នៅចុងវីដេអូ"),
        ("translation flags", "ឃ្លាត្រូវពិនិត្យ"),
        ("delayed", "យឺត"),
        (" overruns", " ឃ្លាលើសពេល"),
        (" accelerated", " ឃ្លាបង្កើនល្បឿន"),
        (" early", " ឃ្លាមុនពេល"),
        (" transcription flags", " ឃ្លាចម្លងសំឡេងត្រូវពិនិត្យ"),
        (" missing speech", " ឃ្លាគ្មានសំឡេង"),
        (" cut off", " ឃ្លាត្រូវបានកាត់"),
        (" voice mismatches", " ឃ្លាខុសសំឡេង"),
        (" missing translations", " ឃ្លាគ្មានការបកប្រែ"),
        ("invented subtitle credit dubbed", "មានការបញ្ចូលសំឡេងឱ្យអក្សរឥណទានដែលម៉ូដែលប្រឌិត"),
        ("Review ", "ពិនិត្យ "),
        ("Running · ", "កំពុងដំណើរការ · "),
        ("Monitor movie", "តាមដានភាពយន្ត"),
        (" media", " វីដេអូ"),
        ("15m Real Movie Clip", _KHMER_TASKS["06_movie_15m"]),
        ("5m Real Movie Clip", _KHMER_TASKS["06_movie_5m"]),
        ("2m Real Movie Clip", _KHMER_TASKS["06_movie_2m"]),
        ("30s Real Movie Clip", _KHMER_TASKS["06_movie_30s"]),
        ("Import licensed zh→km dialogue and verify training rights, language pair and train split", "នាំចូលសន្ទនាចិនទៅខ្មែរដែលមានអាជ្ញាបណ្ណ និងផ្ទៀងផ្ទាត់សិទ្ធិបណ្តុះបណ្តាល"),
        ("Import Khmer recordings with speaker consent, training rights and a validated train split", "នាំចូលសំឡេងខ្មែរដោយមានការយល់ព្រម និងសិទ្ធិបណ្តុះបណ្តាល"),
        ("Validate a licensed zh→km dialogue training split in Datasets.", "ផ្ទៀងផ្ទាត់ទិន្នន័យសន្ទនាចិនទៅខ្មែរដែលមានអាជ្ញាបណ្ណ"),
        ("Add licensed Khmer recordings and verify speaker consent in Datasets.", "បន្ថែមសំឡេងខ្មែរ និងផ្ទៀងផ្ទាត់ការយល់ព្រមពីអ្នកនិយាយ"),
    ):
        text = text.replace(original, translated)
    return text


def _normalize_workflow_state(raw: Any) -> dict[str, Any] | None:
    plain = raw
    if not isinstance(plain, dict):
        return None
    raw_groups = plain.get("groups") or plain.get("tasks") or plain.get("workflow")
    if not isinstance(raw_groups, list) or not raw_groups:
        return None

    def _norm_item(item: dict, idx: int, prefix: str = "") -> dict[str, Any]:
        num = str(item.get("number") or item.get("no") or (f"{prefix}{idx}" if prefix else str(idx)))
        tid = str(item.get("id") or item.get("key") or f"task_{num}")
        title = tr(tid) if tid in _GROUP_IDS else str(item.get("title") or item.get("name") or item.get("label") or tid)
        status = str(item.get("status") or "pending").lower()
        prog = item.get("progress")
        if isinstance(prog, float) and 0.0 <= prog <= 1.0:
            progress = int(round(prog * 100))
        elif isinstance(prog, (int, float)):
            progress = max(0, min(100, int(round(prog))))
        else:
            progress = 100 if status in ("completed", "passed", "ready", "ok") else 0
        activity = str(item.get("current_activity") or item.get("activity") or item.get("stage") or "")
        result = str(item.get("result") or item.get("summary") or item.get("detail") or "")
        duration = str(item.get("duration") or item.get("elapsed") or "")
        action = str(item.get("action_key") or item.get("action") or item.get("action_id") or "")
        action_label = str(item.get("action_label") or "")
        required = bool(item.get("required", status != "optional"))
        raw_children = item.get("children") or item.get("subtasks") or item.get("steps") or []
        children = [
            _norm_item(c, c_idx, f"{num}.")
            for c_idx, c in enumerate(raw_children, start=1)
            if isinstance(c, dict)
        ]
        return {
            "id": tid,
            "number": num,
            "title": _KHMER_TASKS.get(tid, title) if language() == "km" else title,
            "status": status,
            "progress": progress,
            "activity": activity,
            "result": _localized_detail(result),
            "duration": duration,
            "action": action,
            "action_label": action_label,
            "required": required,
            "children": children,
        }

    groups = [_norm_item(g, idx) for idx, g in enumerate(raw_groups, start=1) if isinstance(g, dict)]
    counts = plain.get("counts") if isinstance(plain.get("counts"), dict) else {}
    raw_readiness = plain.get("readiness") if isinstance(plain.get("readiness"), dict) else {}
    readiness: dict[str, dict[str, str]] = {}
    for short_key, flag_key in (
        ("environment", "environment_ready"),
        ("models", "models_ready"),
        ("testing", "testing_ready"),
        ("training", "training_ready"),
        ("export", "export_ready"),
    ):
        if isinstance(raw_readiness.get(short_key), dict):
            readiness[short_key] = raw_readiness[short_key]
        else:
            ready_val = raw_readiness.get(flag_key, plain.get(flag_key))
            readiness[short_key] = {"status": "completed" if ready_val else "pending"}

    overall_pct = plain.get("overall_progress")
    if not isinstance(overall_pct, (int, float)):
        overall_pct = plain.get("overall_percent", plain.get("progress_percent", 0))
    next_act = plain.get("next_action") if isinstance(plain.get("next_action"), dict) else {}

    return {
        "groups": groups,
        "readiness": readiness,
        "movie_summary": plain["movie_summary"] if isinstance(plain.get("movie_summary"), dict) else {},
        "readiness_dimensions": [d for d in plain["readiness_dimensions"] if isinstance(d, dict)]
        if isinstance(plain.get("readiness_dimensions"), list) else [],
        "counts": counts,
        "overall_percent": max(0, min(100, int(round(float(overall_pct or 0))))),
        "headline": _localized_detail(str(plain.get("headline_status") or plain.get("headline") or "")),
        "readiness_explanation": str(plain.get("readiness_explanation") or ""),
        "blocked_items": list(plain.get("blocked_items") or []),
        "next_action": {
            "id": str(next_act.get("key") or next_act.get("id") or next_act.get("action") or "setup"),
            "label": str(next_act.get("label") or next_act.get("title") or tr("continue_workflow")),
            "action": str(next_act.get("key") or next_act.get("action") or next_act.get("id") or "setup"),
            "detail": _localized_detail(str(next_act.get("detail") or "")),
        },
    }


_GROUP_IDS = {"01_environment", "02_models", "03_datasets", "04_automated_tests", "05_ai_model_testing",
              "06_real_movie_testing", "07_model_training", "08_model_optimization", "09_quality_evaluation", "10_final_export"}
_ACTIONS = {
    "setup": "setup", "gpu_setup": "docker_verify_gpu", "open_models": "models",
    "download_models": "download", "open_datasets": "import", "run_tests": "run_now",
    "open_evaluation": "action_evaluate", "test_movie": "test_movie", "open_training": "configure",
    "review_results": "review", "import_modern_movie": "import", "open_export": "export",
    "open_optimization": "optimize", "open_jobs": "monitor", "review_movie": "review",
}


def build_workflow_state(health=None, usage=None, jobs_list=None, models=None, datasets=None,
                         docker_info=None, gpu_state=None, outputs_root=None, hardware=None):
    raw = workflow.build_workflow_state(health=health, hardware=hardware, usage=usage,
        jobs=jobs_list, models=models, datasets=datasets, docker_info=docker_info,
        data_root=(outputs_root or _outputs_root()).parent,
        use_historical_tests=not apple_hardware.is_apple_silicon())
    return _normalize_workflow_state(raw)


def _latest_movie(jobs):
    return max((job for job in jobs if job.get("type") == "movie" and job.get("status") == "completed"
                and any(re.fullmatch(r"movie_khmer(?: \(\d+\))?\.(?:mp4|mkv)", Path(path).name) for path in (job.get("result") or {}).get("outputs", []))),
               key=lambda job: job.get("finished_at") or job.get("created_at") or 0, default=None)


def _preview_lines(job):
    if not job:
        return ""
    jid = str(job.get("id") or "")
    if not jid.isalnum():
        return ""
    folder = _data_root() / "jobs" / jid
    try:
        segments = json.loads((folder / "segments.json").read_text(encoding="utf8"))
        row = next((r for r in reversed(segments) if r.get("km")), segments[-1])
        return f"#{row.get('id')} · {row.get('speaker', '')}\n{row.get('zh', '')}\n{row.get('km', '')}"
    except (OSError, ValueError, IndexError, TypeError, AttributeError):
        return ""


class _BgSignals(QObject):
    finished = Signal(object, object)
    progress = Signal(object)


class _BgTask(QRunnable):
    def __init__(self, work, signals: _BgSignals):
        super().__init__()
        self.work = work
        self.signals = signals

    def run(self) -> None:
        try:
            result = self.work(self.signals.progress.emit)
            error = None
        except Exception as exc:
            result = None
            error = f"{type(exc).__name__}: {exc}"
        try:
            self.signals.finished.emit(result, error)
        except RuntimeError:
            pass


class ResultReviewDialog(QDialog):
    """Dedicated resizable dialog to inspect generated real movie outputs, reports, and translations."""

    def __init__(
        self,
        parent: QWidget | None = None,
        outputs_root: Path | None = None,
        initial_dir: Path | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("result_review_dialog")
        self.setWindowTitle(tr("review_results"))
        self.setMinimumSize(860, 560)
        self.resize(1040, 680)
        self._outputs_root = outputs_root
        self._runs: list[Path] = []
        self._translations: list[dict] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Top selector & media launcher bar
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(QLabel(tr("output_run")))
        self.run_selector = ChoiceBox()
        self.run_selector.setObjectName("review_run_selector")
        self.run_selector.setMinimumWidth(280)
        self.run_selector.currentIndexChanged.connect(self._on_run_changed)
        top.addWidget(self.run_selector, 1)

        self.refresh_btn = button("refresh", self.reload_runs, "review_refresh")
        top.addWidget(self.refresh_btn)
        root.addLayout(top)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_play_movie = button("play_khmer_movie", self._open_movie, "btn_play_movie", primary=True)
        self.btn_play_audio = button("play_khmer_audio", self._open_audio, "btn_play_audio")
        self.btn_open_subtitles = button("open_subtitles", self._open_subtitles, "btn_open_subtitles")
        self.btn_open_folder = button("open_output_folder", self._open_folder, "btn_open_output_folder")
        for btn in (self.btn_play_movie, self.btn_play_audio, self.btn_open_subtitles, self.btn_open_folder):
            actions.addWidget(btn)
        actions.addStretch(1)
        root.addLayout(actions)

        self.empty_label = QLabel(tr("no_movie_outputs"))
        self.empty_label.setObjectName("review_empty_label")
        self.empty_label.setProperty("muted", True)
        self.empty_label.setVisible(False)
        root.addWidget(self.empty_label)

        # Tabs: Translations | Stage Timings | Quality Flags
        self.tabs = QTabWidget()
        self.tabs.setObjectName("review_tabs")

        # Tab 1: Searchable Chinese -> Khmer translation.json table
        trans_tab = QWidget()
        trans_layout = QVBoxLayout(trans_tab)
        trans_layout.setContentsMargins(8, 8, 8, 8)
        trans_layout.setSpacing(8)
        self.trans_search = QLineEdit()
        self.trans_search.setObjectName("review_translation_search")
        self.trans_search.setPlaceholderText(f"{tr('search')} ({tr('zh')} / {tr('km')} / {tr('speaker_name')})…")
        self.trans_search.textChanged.connect(self._filter_translations)
        trans_layout.addWidget(self.trans_search)

        self.trans_table = QTableWidget(0, 6)
        self.trans_table.setObjectName("review_translation_table")
        self.trans_table.setHorizontalHeaderLabels(["#", tr("time"), tr("speaker_name"), tr("zh"), tr("km"), tr("flags")])
        self.trans_table.setAlternatingRowColors(True)
        self.trans_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.trans_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.trans_table.verticalHeader().setVisible(False)
        hdr = self.trans_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        trans_layout.addWidget(self.trans_table, 1)
        self.tabs.addTab(trans_tab, tr("translations"))

        # Tab 2: Stage Timings (processing_report.json)
        stages_tab = QWidget()
        stages_layout = QVBoxLayout(stages_tab)
        stages_layout.setContentsMargins(8, 8, 8, 8)
        stages_layout.setSpacing(8)
        self.stages_summary = QLabel("")
        self.stages_summary.setObjectName("review_stages_summary")
        self.stages_summary.setWordWrap(True)
        stages_layout.addWidget(self.stages_summary)

        self.stages_table = QTableWidget(0, 4)
        self.stages_table.setObjectName("review_stages_table")
        self.stages_table.setHorizontalHeaderLabels([tr("stage"), tr("duration"), "RSS (MB)", tr("detail")])
        self.stages_table.setAlternatingRowColors(True)
        self.stages_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.stages_table.verticalHeader().setVisible(False)
        shdr = self.stages_table.horizontalHeader()
        shdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(3, QHeaderView.Stretch)
        stages_layout.addWidget(self.stages_table, 1)
        self.tabs.addTab(stages_tab, tr("stage_timings"))

        # Tab 3: Quality Flags (quality_report.json)
        quality_tab = QWidget()
        quality_layout = QVBoxLayout(quality_tab)
        quality_layout.setContentsMargins(8, 8, 8, 8)
        quality_layout.setSpacing(8)
        self.quality_summary = QLabel("")
        self.quality_summary.setObjectName("review_quality_summary")
        self.quality_summary.setWordWrap(True)
        quality_layout.addWidget(self.quality_summary)
        self.quality_view = ResultView("review_quality_view")
        quality_layout.addWidget(self.quality_view, 1)
        self.tabs.addTab(quality_tab, tr("quality_flags"))

        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(button("close", self.close, "review_close"))
        root.addLayout(footer)

        self.reload_runs(initial_dir=initial_dir)

    def reload_runs(self, initial_dir: Path | None = None) -> None:
        self._runs = _discover_movie_outputs(self._outputs_root)
        if initial_dir is not None and initial_dir.is_dir() and initial_dir not in self._runs:
            self._runs.insert(0, initial_dir)
        self.run_selector.blockSignals(True)
        self.run_selector.clear()
        for run_dir in self._runs:
            self.run_selector.addItem(run_dir.name, str(run_dir))
        if initial_dir is not None:
            idx = self.run_selector.findData(str(initial_dir))
            if idx >= 0:
                self.run_selector.setCurrentIndex(idx)
        self.run_selector.blockSignals(False)

        has_runs = bool(self._runs)
        self.empty_label.setVisible(not has_runs)
        self.tabs.setVisible(has_runs)
        if has_runs:
            self._load_run(Path(self.run_selector.currentData()))
        else:
            for btn in (self.btn_play_movie, self.btn_play_audio, self.btn_open_subtitles, self.btn_open_folder):
                btn.setEnabled(False)

    def _current_run_dir(self) -> Path | None:
        data = self.run_selector.currentData()
        return Path(data) if data else None

    def _on_run_changed(self, _index: int) -> None:
        run_dir = self._current_run_dir()
        if run_dir is not None:
            self._load_run(run_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _load_run(self, run_dir: Path) -> None:
        self._movie = workflow.latest_movie_output(run_dir) or run_dir / "movie_khmer.mp4"
        artifact = self._attempt_artifact
        self.btn_play_movie.setEnabled(self._movie.is_file())
        self.btn_play_audio.setEnabled(any(artifact(name).is_file() for name in self._audio_files))
        self.btn_open_subtitles.setEnabled(any(artifact(name).is_file() for name in self._subtitle_files))
        self.btn_open_folder.setEnabled(run_dir.is_dir())

        # Translations
        trans_data = self._load_json(artifact("translation.json"))
        self._translations = trans_data if isinstance(trans_data, list) else []
        self._filter_translations(self.trans_search.text())

        # Stage timings
        proc = self._load_json(artifact("processing_report.json"))
        self.stages_table.setRowCount(0)
        if isinstance(proc, dict):
            stages = proc.get("stages") if isinstance(proc.get("stages"), dict) else {}
            total_s = sum(
                float(s.get("seconds", 0))
                for s in stages.values()
                if isinstance(s, dict) and isinstance(s.get("seconds"), (int, float))
            )
            models = proc.get("models") if isinstance(proc.get("models"), dict) else {}
            model_str = ", ".join(f"{k}={v}" for k, v in models.items())
            self.stages_summary.setText(
                f"Mode: {proc.get('mode', '—')} · Profile: {proc.get('profile', '—')} · "
                f"Total: {total_s:.1f}s" + (f" · Models: {model_str}" if model_str else "")
            )
            self.stages_table.setRowCount(len(stages))
            for r, (stage_name, info) in enumerate(stages.items()):
                info_dict = info if isinstance(info, dict) else {}
                secs = info_dict.get("seconds")
                rss = info_dict.get("rss_mb")
                extras = {
                    k: v
                    for k, v in info_dict.items()
                    if k not in ("seconds", "rss_mb", "fingerprint")
                }
                self.stages_table.setItem(r, 0, QTableWidgetItem(str(stage_name)))
                self.stages_table.setItem(r, 1, QTableWidgetItem(f"{secs:.2f}s" if isinstance(secs, (int, float)) else "—"))
                self.stages_table.setItem(r, 2, QTableWidgetItem(f"{rss:.1f}" if isinstance(rss, (int, float)) else "—"))
                self.stages_table.setItem(r, 3, QTableWidgetItem(show(extras) if extras else ""))
        else:
            self.stages_summary.setText(tr("empty"))

        # Quality report
        qual = self._load_json(artifact("quality_report.json"))
        if isinstance(qual, dict):
            problems = qual.get("problems") or []
            flagged = qual.get("flagged_translation") or {}
            audio = qual.get("audio") if isinstance(qual.get("audio"), dict) else {}
            peak = audio.get("peak_dbfs")
            rms = audio.get("rms_dbfs")
            parts = [
                f"Segments: {qual.get('segments', '—')}",
                f"Flagged translations: {len(flagged)}",
                f"Problems: {len(problems)}",
            ]
            if isinstance(peak, (int, float)) and isinstance(rms, (int, float)):
                parts.append(f"Audio: peak {peak:.1f} dBFS, rms {rms:.1f} dBFS")
            self.quality_summary.setText(" · ".join(parts))
            self.quality_view.set_value(qual)
        else:
            self.quality_summary.setText(tr("empty"))
            self.quality_view.set_value(None)

    def _filter_translations(self, query: str) -> None:
        needle = (query or "").strip().lower()
        rows = []
        for idx, seg in enumerate(self._translations, start=1):
            if not isinstance(seg, dict):
                continue
            zh = str(seg.get("zh") or "")
            km = str(seg.get("km") or "")
            spk = str(seg.get("speaker") or "")
            flags = seg.get("translation_flags") or seg.get("flags") or []
            flags_str = ", ".join(str(f) for f in flags) if isinstance(flags, list) else str(flags)
            if needle and needle not in f"{zh} {km} {spk} {flags_str}".lower():
                continue
            rows.append((seg.get("id", idx), seg.get("start"), seg.get("end"), spk, zh, km, flags_str))

        self.trans_table.setRowCount(len(rows))
        for r, (seg_id, start, end, spk, zh, km, flags_str) in enumerate(rows):
            t_str = f"{start:.1f}-{end:.1f}s" if isinstance(start, (int, float)) and isinstance(end, (int, float)) else "—"
            self.trans_table.setItem(r, 0, QTableWidgetItem(str(seg_id)))
            self.trans_table.setItem(r, 1, QTableWidgetItem(t_str))
            self.trans_table.setItem(r, 2, QTableWidgetItem(spk))
            self.trans_table.setItem(r, 3, QTableWidgetItem(zh))
            self.trans_table.setItem(r, 4, QTableWidgetItem(km))
            flag_item = QTableWidgetItem(flags_str)
            if flags_str:
                flag_item.setForeground(QBrush(QColor(STATE_COLORS["warning"])))
            self.trans_table.setItem(r, 5, flag_item)

    _audio_files = ("movie_khmer_audio.wav", "khmer_dialogue.wav")
    _subtitle_files = ("movie_khmer.srt", "movie_bilingual.srt", "movie_khmer.ass")

    def _attempt_artifact(self, filename: str) -> Path:
        return workflow.movie_attempt_artifact(self._movie, filename)

    def _open_artifact(self, filenames: tuple[str, ...]) -> None:
        if self._current_run_dir() is None:
            return
        for filename in filenames:
            candidate = self._attempt_artifact(filename)
            if candidate.is_file():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(candidate)))
                return

    def _open_movie(self) -> None:
        if self._current_run_dir() is not None and self._movie.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._movie)))

    def _open_audio(self) -> None:
        self._open_artifact(self._audio_files)

    def _open_subtitles(self) -> None:
        self._open_artifact(self._subtitle_files)

    def _open_folder(self) -> None:
        run_dir = self._current_run_dir()
        if run_dir is not None and run_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run_dir)))


class SinglePageDashboard(QWidget):
    """Unified single-page Shadow AI Studio dashboard (Sections B through F)."""

    live = True
    key = "dashboard"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("single_page_dashboard")

        # Live state caches (populated via silent HTTP API + throttled cached Docker check)
        self._health_data: dict = {}
        self._usage_data: dict = {}
        self._hardware_data: dict = {}
        self._jobs_data: list[dict] = []
        self._models_data: list[dict] = []
        self._datasets_data: list[dict] = []
        self._docker_info: dict = {}
        self._workflow_state: dict = {}
        self._next_action_id: str = "setup"

        self._refresh_pending = 0
        self._docker_refreshing = False
        self._last_docker_check: float = 0.0
        self._bg_busy = False
        self._preview = ""
        self._active_preview_id = None
        self._building_state = False
        self._shutting_down = False
        self._bg_signals: list[_BgSignals] = []
        self._bg_pool = QThreadPool(self)
        self._bg_pool.setMaxThreadCount(2)

        # Tree UI state preservation across 5s refreshes
        self._user_expanded: dict[str, bool] = {}
        self._building_tree = False

        # Bounded incremental live logs
        self._log_seen_max = 1500
        self._log_seen: set[tuple] = set()
        self._log_seen_order: deque[tuple] = deque()

        # Collapsible drawer state
        self._drawer_expanded = True
        self._last_drawer_sizes: list[int] = [520, 190]

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        # Hidden/compact error banner (only visible on API error, e.g. 401)
        self.problem = QLabel("")
        self.problem.setObjectName("dashboard_error")
        self.problem.setWordWrap(True)
        self.problem.setVisible(False)
        self.problem.setStyleSheet(
            f"background-color: {COLORS['danger_bg']};"
            f" border: 1px solid {COLORS['danger_border']};"
            f" border-radius: 6px; padding: 6px 10px; color: {COLORS['danger_text']};"
        )
        root.addWidget(self.problem)

        # Compatibility labels kept updated for health/worker state
        self.health = QLabel(tr("loading"))
        self.health.setObjectName("health")
        self.health.setVisible(False)
        self.worker = QLabel("")
        self.worker.setObjectName("worker")
        self.worker.setVisible(False)
        root.addWidget(self.health)
        root.addWidget(self.worker)

        # --- Section B: Compact System Resource Row (4 MetricCards) ---
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.cpu_card = MetricCard("cpu", ACCENTS["cpu"], show_sparkline=True, name="metric_cpu")
        self._apple_silicon = apple_hardware.is_apple_silicon()
        ram_key = "unified_memory" if self._apple_silicon else "ram"
        self.ram_card = MetricCard(ram_key, ACCENTS["ram"], show_sparkline=True, name="metric_ram")
        self.gpu_card = MetricCard("gpu", ACCENTS["gpu"], show_sparkline=True, name="metric_gpu")
        self.disk_card = MetricCard("disk_free", ACCENTS["vram"], show_sparkline=True, name="metric_disk")
        for card in (self.cpu_card, self.ram_card, self.gpu_card, self.disk_card):
            card.setMaximumHeight(112)
            kpi_row.addWidget(card, 1)
        root.addLayout(kpi_row)

        # --- Section C: Overall Readiness & Progress Bar (#readinessBox) ---
        self.readiness_box = QFrame()
        self.readiness_box.setObjectName("readinessBox")
        self.readiness_box.setStyleSheet(
            f"QFrame#readinessBox {{"
            f" background-color: {COLORS['surface']};"
            f" border: 1px solid {COLORS['border']};"
            f" border-radius: 8px;"
            f"}}"
        )
        r_layout = QVBoxLayout(self.readiness_box)
        r_layout.setContentsMargins(12, 8, 12, 8)
        r_layout.setSpacing(6)

        self.readiness_strip = QWidget()
        self.readiness_strip.setObjectName("readiness_strip")
        strip_layout = QVBoxLayout(self.readiness_strip)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        strip_layout.setSpacing(5)
        self.dimension_pills: dict[str, QLabel] = {}
        for row_ids in (
            ("processing", "automated_quality"),
            ("engineering", "runtime", "human_quality", "training", "commercial"),
        ):
            row = QHBoxLayout()
            row.setSpacing(6)
            for key in row_ids:
                pill = QLabel()
                pill.setObjectName(f"readiness_{key}")
                pill.setTextFormat(Qt.PlainText)
                pill.setWordWrap(True)
                self.dimension_pills[key] = pill
                row.addWidget(pill, 1)
            strip_layout.addLayout(row)
            if "automated_quality" in row_ids:
                self.movie_warning_counts = QLabel()
                self.movie_warning_counts.setObjectName("movie_warning_counts")
                self.movie_warning_counts.setTextFormat(Qt.PlainText)
                self.movie_warning_counts.setProperty("muted", True)
                self.movie_warning_counts.setWordWrap(True)
                strip_layout.addWidget(self.movie_warning_counts)
        r_layout.addWidget(self.readiness_strip)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.readiness_pills: dict[str, QLabel] = {}
        for pill_key, label_key in (
            ("environment", "env_ready"),
            ("models", "models_ready"),
            ("testing", "testing_ready"),
            ("training", "training_ready"),
            ("export", "export_ready"),
        ):
            pill = QLabel(tr(label_key))
            pill.setObjectName(f"pill_{pill_key}")
            self._style_pill(pill, "pending")
            self.readiness_pills[pill_key] = pill
            pills_row.addWidget(pill)


        self.readiness_counts = QLabel("")
        self.readiness_counts.setObjectName("readiness_counts")
        self.readiness_counts.setProperty("muted", True)
        self.readiness_counts.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        pills_row.addWidget(self.readiness_counts, 1)
        r_layout.addLayout(pills_row)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(10)
        self.overall_progress = QProgressBar()
        self.overall_progress.setObjectName("overallProgress")
        self.overall_progress.setRange(0, 100)
        self.overall_progress.setValue(0)
        self.overall_progress.setFormat(f"{tr('overall_progress')}: %p%")
        self.overall_progress.setFixedHeight(28 if language() == "km" else 22)
        prog_row.addWidget(self.overall_progress, 1)

        self.readiness_headline = QLabel(tr("loading"))
        self.readiness_headline.setObjectName("readiness_headline")
        self.readiness_headline.setWordWrap(True)
        self.readiness_headline.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        prog_row.addWidget(self.readiness_headline, 1)
        r_layout.addLayout(prog_row)

        self.readiness_explanation_label = QLabel("")
        self.readiness_explanation_label.setObjectName("readiness_explanation")
        self.readiness_explanation_label.setWordWrap(True)
        self.readiness_explanation_label.setTextFormat(Qt.PlainText)
        self.readiness_explanation_label.setVisible(False)
        self.readiness_explanation_label.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-size: 13px; background: transparent;"
        )
        r_layout.addWidget(self.readiness_explanation_label)
        root.addWidget(self.readiness_box)

        # Primary actions and service menu
        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        # 1. Continue Workflow + compact dropdown menu button
        continue_group = QHBoxLayout()
        continue_group.setSpacing(2)
        self.btn_continue_workflow = button(
            "continue_workflow", self._run_continue_workflow, "btn_continue_workflow", primary=True
        )
        self.btn_continue_menu = QPushButton("▼")
        self.btn_continue_menu.setToolTip(tr("fix_continue"))
        self.btn_continue_menu.setObjectName("btn_continue_menu")
        self.btn_continue_menu.setProperty("primary", True)
        self.btn_continue_menu.setFixedWidth(30)
        self.continue_menu = QMenu(self)
        self.continue_menu.setObjectName("continue_workflow_menu")
        self.continue_menu.addAction(tr("action_setup_all"), self._run_setup_all)
        self.continue_menu.addAction(tr("fix_continue").replace("&", "&&"), self._fix_continue)
        self.continue_menu.addAction(tr("verify_completed"), lambda: self._dispatch_action("verify"))
        self.continue_menu.addSeparator()
        self.continue_menu.addAction(tr("docker_start_all"), lambda: self._run_docker_action("up"))
        self.continue_menu.addAction(tr("docker_stop_all"), lambda: self._run_docker_action("down"))
        self.continue_menu.addAction(tr("docker_restart"), lambda: self._run_docker_action("restart"))
        self.continue_menu.addAction(tr("gpu_check"), lambda: self._run_docker_action("gpu_check"))
        self.btn_continue_menu.setMenu(self.continue_menu)
        self.btn_continue_menu.setStyleSheet("QPushButton {padding:0;} QPushButton::menu-indicator {image:none;}")
        continue_group.addWidget(self.btn_continue_workflow)
        continue_group.addWidget(self.btn_continue_menu)
        actions_row.addLayout(continue_group)

        actions_row.addWidget(button("run_all_tests", self._run_all_tests, "btn_run_all_tests"))
        self.btn_import = button("import_modern_movie", self._import_modern_movie, "btn_import_modern_movie")
        actions_row.addWidget(self.btn_import)
        # 2. Test Movie
        self.btn_test_movie = button("test_movie", lambda: self.app.open_tool("movie"), "btn_test_movie")
        actions_row.addWidget(self.btn_test_movie)

        # 3. Start Training
        self.btn_start_training = button("start_training", lambda: self.app.open_tool("training"), "btn_start_training")
        actions_row.addWidget(self.btn_start_training)

        # 4. Review Results
        self.btn_review_results = button("review_results", self.open_result_review, "btn_review_results")
        actions_row.addWidget(self.btn_review_results)
        self.btn_history = QPushButton("▾")
        self.btn_history.setObjectName("btn_movie_history")
        self.btn_history.setToolTip(tr("movie_history"))
        self.btn_history.setFixedWidth(30)
        self.btn_history.setStyleSheet("QPushButton {padding:0; font-size:16px;}")
        self.btn_history.clicked.connect(self._movie_history)
        actions_row.addWidget(self.btn_history)

        # 5. Tools ▾
        self.btn_tools_menu = QPushButton(tr("tools_menu"))
        self.btn_tools_menu.setObjectName("btn_tools_menu")
        self.tools_menu = QMenu(self)
        self.tools_menu.setObjectName("tools_popup_menu")
        for tool_key, label_key in _TOOL_MENU_ITEMS:
            self.tools_menu.addAction(tr(label_key), lambda _=False, k=tool_key: self.app.open_tool(k))
        self.btn_tools_menu.setMenu(self.tools_menu)
        actions_row.addWidget(self.btn_tools_menu)

        # 6. Settings
        self.btn_settings = button("settings", lambda: self.app.open_tool("settings"), "btn_settings")
        actions_row.addWidget(self.btn_settings)

        actions_row.addStretch(1)
        actions_row.setSpacing(5)
        root.addLayout(actions_row)

        # --- Section E & F: Splitter with Unified Workflow Tree + Collapsible Bottom Drawer ---
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setObjectName("dashboard_splitter")
        self.splitter.setChildrenCollapsible(False)

        # Section E: Unified Expandable Workflow Table
        self.workflow_tree = QTreeWidget()
        self.workflow_tree.setObjectName("workflow_tree")
        self.workflow_tree.setColumnCount(8)
        self.workflow_tree.setHeaderLabels([
            tr("workflow_no"),
            tr("workflow_task"),
            tr("status"),
            tr("progress"),
            tr("current_activity"),
            tr("result"),
            tr("duration"),
            tr("action"),
        ])
        self.workflow_tree.setAlternatingRowColors(True)
        self.workflow_tree.setRootIsDecorated(True)
        self.workflow_tree.setUniformRowHeights(True)
        self.workflow_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.workflow_tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        whdr = self.workflow_tree.header()
        whdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        whdr.setSectionResizeMode(1, QHeaderView.Interactive)
        whdr.resizeSection(1, 240)
        whdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        whdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        whdr.setSectionResizeMode(4, QHeaderView.Stretch)
        whdr.setSectionResizeMode(5, QHeaderView.Interactive)
        whdr.resizeSection(5, 160)
        whdr.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        whdr.setSectionResizeMode(7, QHeaderView.Fixed)
        whdr.resizeSection(7, 144)
        self.workflow_tree.itemExpanded.connect(self._on_tree_expanded)
        self.workflow_tree.itemCollapsed.connect(self._on_tree_collapsed)
        self.workflow_tree.itemDoubleClicked.connect(self._on_tree_double_clicked)
        for column in (4, 5, 6):
            self.workflow_tree.hideColumn(column)
        whdr.setStretchLastSection(False)
        whdr.setSectionResizeMode(1, QHeaderView.Stretch)
        whdr.setSectionResizeMode(3, QHeaderView.Fixed)
        whdr.resizeSection(3, 105)
        self.workflow_tree.setStyleSheet("QTreeWidget::item { min-height: 30px; padding: 2px 4px; }")
        self.workflow_tree.currentItemChanged.connect(self._show_details)
        workspace = QSplitter(Qt.Horizontal)
        workspace.setObjectName("workflow_workspace")
        workspace.setChildrenCollapsible(False)
        workspace.addWidget(self.workflow_tree)
        self.detail_panel = QTextBrowser()
        self.detail_panel.setObjectName("workflow_details")
        self.detail_panel.setStyleSheet("QTextBrowser {background:#1a1d23; border:1px solid #373e50; border-radius:6px; padding:8px; font-size:14px;}")
        workspace.addWidget(self.detail_panel)
        workspace.setSizes([720, 480])
        self.splitter.addWidget(workspace)

        # Section F: Compact Collapsible Bottom Drawer
        self.drawer_frame = QFrame()
        self.drawer_frame.setObjectName("bottom_drawer")
        self.drawer_frame.setStyleSheet(
            f"QFrame#bottom_drawer {{"
            f" background-color: {COLORS['surface']};"
            f" border: 1px solid {COLORS['border']};"
            f" border-radius: 6px;"
            f"}}"
        )
        d_layout = QVBoxLayout(self.drawer_frame)
        d_layout.setContentsMargins(8, 4, 8, 6)
        d_layout.setSpacing(4)

        drawer_hdr = QHBoxLayout()
        drawer_hdr.setSpacing(8)
        self.btn_toggle_drawer = QPushButton(f"▾ {tr('toggle_drawer').replace('&', '&&')}")
        self.btn_toggle_drawer.setObjectName("btn_toggle_drawer")
        self.btn_toggle_drawer.setFlat(True)
        self.btn_toggle_drawer.setStyleSheet(f"color: {COLORS['subheading']}; font-weight: 600; text-align: left; padding: 2px 6px;")
        self.btn_toggle_drawer.clicked.connect(self.toggle_drawer)
        drawer_hdr.addWidget(self.btn_toggle_drawer)
        drawer_hdr.addStretch(1)
        d_layout.addLayout(drawer_hdr)

        self.drawer_tabs = QTabWidget()
        self.drawer_tabs.setObjectName("drawer_tabs")

        # Drawer Tab 1: Live Logs
        logs_tab = QWidget()
        logs_layout = QVBoxLayout(logs_tab)
        logs_layout.setContentsMargins(4, 4, 4, 4)
        logs_layout.setSpacing(6)
        log_bar = QHBoxLayout()
        log_bar.setSpacing(6)
        self.drawer_log_level = ChoiceBox()
        self.drawer_log_level.setObjectName("drawer_log_level")
        for val in ("", "info", "warning", "error"):
            self.drawer_log_level.addItem(val.upper() if val else tr("all"), val)
        self.drawer_log_search = QLineEdit()
        self.drawer_log_search.setObjectName("drawer_log_search")
        self.drawer_log_search.setPlaceholderText(tr("search"))
        self.drawer_log_autoscroll = QCheckBox(tr("auto_scroll"))
        self.drawer_log_autoscroll.setChecked(True)
        btn_copy_logs = button("copy", self._copy_logs, "drawer_log_copy")
        btn_clear_logs = button("clear", self._clear_logs, "drawer_log_clear")
        for w in (self.drawer_log_level, self.drawer_log_search, self.drawer_log_autoscroll, btn_copy_logs, btn_clear_logs):
            log_bar.addWidget(w)
        logs_layout.addLayout(log_bar)

        self.log_viewer = LogViewer("drawer_log_viewer")
        self.log_viewer.setMinimumHeight(80)
        self.drawer_log_level.currentIndexChanged.connect(
            lambda _: self.log_viewer.set_level_filter(str(self.drawer_log_level.currentData() or ""))
        )
        self.drawer_log_search.textChanged.connect(self.log_viewer.set_search_filter)
        self.drawer_log_autoscroll.toggled.connect(self.log_viewer.set_auto_scroll)
        logs_layout.addWidget(self.log_viewer, 1)
        self.drawer_tabs.addTab(logs_tab, tr("tab_live_logs"))

        # Drawer Tab 2: Latest Results
        results_tab = QWidget()
        results_layout = QVBoxLayout(results_tab)
        results_layout.setContentsMargins(4, 4, 4, 4)
        results_layout.setSpacing(6)
        self.results_table = QTableWidget(0, 5)
        self.results_table.setObjectName("drawer_results_table")
        self.results_table.setHorizontalHeaderLabels([tr("id"), tr("type"), tr("status"), tr("stage"), tr("created_at")])
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.verticalHeader().setVisible(False)
        rhdr = self.results_table.horizontalHeader()
        rhdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        rhdr.setStretchLastSection(True)
        self.results_table.cellDoubleClicked.connect(self._review_row)
        results_layout.addWidget(self.results_table, 1)
        self.drawer_tabs.addTab(results_tab, tr("latest_results"))

        # Drawer Tab 3: what is not finished, why, and what to do, plus a history of status changes
        self.todo_view = LogViewer("drawer_todo")
        self.todo_view.set_auto_scroll(False)
        self.drawer_tabs.addTab(self.todo_view, tr("tab_todo"))

        d_layout.addWidget(self.drawer_tabs, 1)
        self.splitter.addWidget(self.drawer_frame)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([520, 190])
        root.addWidget(self.splitter, 1)

        # Render initial workflow skeleton immediately so UI is populated on frame 1
        self.apply_workflow_state(build_workflow_state())
        self.toggle_drawer()

    # --- Styling helpers -------------------------------------------------------------------------

    def _style_pill(self, label: QLabel, status: str) -> None:
        color = _status_color(status)
        label.setStyleSheet(
            f"background-color: {COLORS['elevated']};"
            f" border: 1px solid {color};"
            f" border-radius: 10px;"
            f" padding: 2px 10px;"
            f" color: {color};"
            f" font-size: 11px;"
            f" font-weight: 600;"
        )

    # --- Lifecycle & silent 5-second monitoring --------------------------------------------------

    def activate(self) -> None:
        self.refresh()

    def is_refreshing(self) -> bool:
        return self._refresh_pending > 0

    def refresh(self) -> None:
        """Pure HTTP API refresh; never spawns subprocesses on the 5s tick."""
        if self._shutting_down or self._refresh_pending > 0:
            return
        self._refresh_pending = 5
        self.problem.setVisible(False)

        def _done():
            self._refresh_pending = max(0, self._refresh_pending - 1)
            if self._refresh_pending == 0:
                self._rebuild_workflow()

        def _on_health(data):
            try:
                self.apply_health(data)
            finally:
                _done()

        def _on_usage(data):
            try:
                self.apply_usage(data)
            finally:
                _done()

        def _on_jobs(data):
            try:
                self._jobs_data = data if isinstance(data, list) else []
                self._update_latest_results()
                self._ingest_job_logs()
                self._refresh_worker_logs()
            finally:
                _done()

        def _on_models(data):
            try:
                if isinstance(data, list):
                    self._models_data = data
                elif isinstance(data, dict) and isinstance(data.get("models"), list):
                    self._models_data = data["models"]
            finally:
                _done()

        def _on_datasets(data):
            try:
                self._datasets_data = data if isinstance(data, list) else []
            finally:
                _done()

        def _on_health_err(msg):
            try:
                self._show_error(msg)
            finally:
                _done()

        def _on_auth_err(msg):
            try:
                self.problem.setText(f"{tr('error')}: {msg}")
                self.problem.setVisible(True)
            finally:
                _done()

        def _on_silent_err(_msg):
            _done()

        self.app.api.get("/health", _on_health, _on_health_err, self)
        self.app.api.get("/usage", _on_usage, _on_auth_err, self)
        self.app.api.get("/jobs", _on_jobs, _on_silent_err, self, limit=40)
        self.app.api.get("/models", _on_models, _on_silent_err, self)
        self.app.api.get("/datasets", _on_datasets, _on_silent_err, self)

        if not self._hardware_data:
            self.app.api.get("/hardware", self._apply_hardware, lambda _e: None, self)

        # Throttled (>= 60s) one-time cached lightweight Docker/GPU status in background thread
        now = time.monotonic()
        if (
            not self._docker_refreshing
            and (self._last_docker_check == 0.0 or (now - self._last_docker_check) >= _DOCKER_POLL_INTERVAL_S)
            and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
        ):
            self._poll_docker_lightweight()

    def _poll_docker_lightweight(self) -> None:
        docker_ctrl = _import_docker_ctrl()
        if docker_ctrl is None or not hasattr(docker_ctrl, "docker_status"):
            return
        self._docker_refreshing = True
        self._last_docker_check = time.monotonic()

        def _work(_emit):
            return docker_ctrl.docker_status(lightweight=True)

        def _done(result, _err):
            self._docker_refreshing = False
            if isinstance(result, dict):
                self._docker_info = result
                self._apply_docker_badges(result)
                self._update_gpu_card()
                self._rebuild_workflow()

        self._run_bg(_work, _done)

    def _apply_docker_badges(self, info: dict) -> None:
        running = bool(info.get("running"))
        if hasattr(self.app, "set_docker_status"):
            self.app.set_docker_status(running)

    def _apply_hardware(self, data: Any) -> None:
        if isinstance(data, dict):
            self._hardware_data = data
            self._update_gpu_card()
            self._rebuild_workflow()

    def _show_error(self, message: str) -> None:
        self._health_data = {}
        if hasattr(self.app, "offline_badge"):
            self.app.offline_badge.hide()
        self.problem.setText(f"{tr('error')}: {message}")
        self.problem.setVisible(True)
        self.health.setText(tr("api_down"))
        self.worker.setText("")
        if hasattr(self.app, "set_header_status"):
            self.app.set_header_status(tr("api_down"), "error")

    def apply_health(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._health_data = data
        self.health.setText(tr("api_ok"))
        worker_up = bool(data.get("worker_alive"))
        self.worker.setText(tr("worker_up") if worker_up else tr("worker_down"))
        if hasattr(self.app, "set_header_status"):
            if worker_up:
                self.app.set_header_status(f"{tr('api_ok')} · {tr('worker_up')}", "ok")
            else:
                self.app.set_header_status(f"{tr('api_ok')} · {tr('worker_down')}", "warning")
        if hasattr(self.app, "set_offline_status"):
            strict = bool(data.get("offline"))
            local = bool(data.get("offline_inference", strict))
            self.app.set_offline_status(local)
            if hasattr(self.app, "offline_badge"):
                badge = self.app.offline_badge
                km = language() == "km"
                if "offline_inference" in data:
                    if local:
                        badge.setText(tr("offline_mode") if strict else ("AI ក្នុងម៉ាស៊ីន" if km else "Offline AI"))
                    else:
                        badge.setText("ពិនិត្យរបៀប AI" if km else "Check AI mode")
                download = (("បិទការទាញយក" if km else "Downloads disabled") if strict
                            else ("អនុញ្ញាតការទាញយក" if km else "Downloads allowed"))
                badge.setToolTip(f"{tr('offline_inference') if local else tr('online_mode')} · {download}")

    def apply_usage(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._usage_data = data
        cpu = data.get("cpu_percent")
        hardware = self._hardware_data.get("hardware", self._hardware_data)
        cores = hardware.get("cpu_cores") or hardware.get("cpu_count") or data.get("cpu_count")
        if not self._apple_silicon:
            self._update_cpu_card(cpu, cores)
            ram_used = data.get("ram_used_gb")
            ram_pct = data.get("ram_percent")
            ram_total = data.get("ram_total_gb")
            if isinstance(ram_used, (int, float)) and isinstance(ram_total, (int, float)):
                ram_detail = f"{ram_used:.1f} / {ram_total:.0f} GB"
            elif isinstance(ram_used, (int, float)):
                ram_detail = f"{ram_used:.1f} GB used"
            else:
                ram_detail = ""
            self.ram_card.set_metric(
                f"{ram_pct:.0f}%" if isinstance(ram_pct, (int, float)) else None,
                ram_detail,
                sample=ram_pct,
            )

        self._update_gpu_card()

        disk_free = data.get("disk_free_gb")
        if not isinstance(disk_free, (int, float)):
            hw_info = self._hardware_data.get("hardware") if isinstance(self._hardware_data, dict) else {}
            disk_free = hw_info.get("disk_free_gb") if isinstance(hw_info, dict) else None
        disk_pct = data.get("disk_used_percent")
        storage_summary = _format_storage_summary(data.get("storage"))
        disk_detail = storage_summary or (f"{disk_pct:.0f}% used" if isinstance(disk_pct, (int, float)) else "")
        disk_value = (
            f"{disk_free:.1f} GB" if isinstance(disk_free, (int, float))
            else (f"{100.0 - disk_pct:.0f}%" if isinstance(disk_pct, (int, float)) else None)
        )
        self.disk_card.set_metric(
            disk_value,
            disk_detail,
            sample=disk_pct,
        )

    def _update_cpu_card(self, cpu, cores):
        detail = f"{cores}{tr('gpu_core_suffix')}" if cores else ""
        self.cpu_card.set_metric(f"{cpu:.0f}%" if isinstance(cpu, (int, float)) else None, detail, sample=cpu)

    def _update_gpu_card(self) -> None:
        gpu_state = reconcile_gpu_status(
            usage=self._usage_data,
            docker_info=self._docker_info,
            hardware=self._hardware_data,
            health=self._health_data,
        )
        self.gpu_card.set_metric(gpu_state.get("value"), gpu_state.get("detail") or "", sample=gpu_state.get("sample"))
        if hasattr(self.app, "set_mode_status"):
            self.app.set_mode_status(gpu_state.get("worker_mode") == "gpu")

    # --- Workflow table rendering with state preservation ----------------------------------------

    def _rebuild_workflow(self) -> None:
        if self._shutting_down:
            return
        if self._building_state:
            self._recheck = True
            return
        self._building_state = True
        self._recheck = False
        snapshot = dict(health=self._health_data, usage=self._usage_data, jobs_list=self._jobs_data,
                        models=self._models_data, datasets=self._datasets_data,
                        docker_info=self._docker_info, hardware=self._hardware_data)

        def work(_emit):
            jobs = snapshot["jobs_list"]
            movie = next((j for j in jobs if j.get("type") == "movie" and j.get("status") == "running"), None)
            host = apple_hardware.host_usage() if self._apple_silicon else {}
            return (build_workflow_state(**snapshot), _preview_lines(movie or _latest_movie(jobs)),
                    _gpu_sample(), host, movie.get("id") if movie else None)

        def done(result, err):
            self._building_state = False
            if err:
                self._append_log(f"[ERROR] {err}")
            else:
                state, self._preview, gpu_sample, host, self._active_preview_id = result
                if host:
                    self._update_cpu_card(host.get("cpu_percent"), host.get("cpu_cores"))
                    used, total = host["used_gib"], host["total_gib"]
                    pct = 100 * used / total
                    self.ram_card.set_metric(f"{pct:.0f}%", f"{used:.1f} / {total:.0f} GiB", sample=pct)
                if gpu_sample and self._docker_info.get("gpu"):
                    self._docker_info["gpu"] = {**self._docker_info["gpu"], **gpu_sample}
                    self._update_gpu_card()
                self.apply_workflow_state(state)
                if getattr(self, "_continue_after_setup", False):
                    self._continue_after_setup = False
                    if self._next_action_id != "setup":
                        self._run_continue_workflow()
                elif getattr(self, "_workflow_chaining", False) and not self._bg_busy and not self._recheck:
                    nxt = self._next_action_id
                    seen = getattr(self, "_chained_actions", set())
                    if nxt and nxt not in seen:
                        seen.add(nxt)
                        self._chained_actions = seen
                        if nxt in ("setup", "setup_all", "run_tests", "tests", "docker_start", "start_docker"):
                            self._dispatch_action(nxt)
                        else:
                            self._workflow_chaining = False
                            self._dispatch_action(nxt)
                    else:
                        self._workflow_chaining = False
            if self._recheck:
                self._rebuild_workflow()
        self._run_bg(work, done)

    def _show_details(self, *_):
        if self._building_tree:
            return
        from html import escape

        def clean(value):
            return escape(redact_secrets(str(value))).replace("\n", "<br>")

        item = self.workflow_tree.currentItem()
        parts = []
        if item:
            parts.append(f"<b style='color:#bea8ff'>{clean(item.text(1))}</b> · {clean(item.text(2))}")
            if item.childCount():
                complete = sum(item.child(i).text(2) == tr("completed") for i in range(item.childCount()))
                parts.append(f"{tr('completed')} · {complete}/{item.childCount()}")
            else:
                parts.append(clean(item.text(5)))
            for i in range(item.childCount()):
                child = item.child(i)
                color = child.foreground(2).color().name()
                parts.append(f"<b>{clean(child.text(1))}</b> "
                             f"<span style='color:{color}'>{clean(child.text(2))}</span><br>{clean(child.text(5))}")
        active = [j for j in self._jobs_data if j.get("status") in ("running", "preparing", "queued", "resuming")]
        if active:
            parts.append(f"<b>{tr('current_activity')} · {len(active)}</b>")
            for j in active[:3]:
                pct = round((j.get("progress") or 0) * 100)
                stage = j.get("stage") or tr(str(j.get("status")))
                parts.append(clean(" · ".join(filter(None, [str(j.get("type")), stage, f"{pct}%", j.get("message")]))))
        if self._active_preview_id and self._preview:
            parts.append(clean(self._preview))
        latest = _latest_movie(self._jobs_data)
        if latest:
            name = Path((latest.get("params") or {}).get("input", "")).name
            parts.append(f"<b style='color:#bea8ff'>{tr('output_run')}</b> · {clean(name)}")
        if self._preview and not self._active_preview_id:
            parts.append(clean(self._preview))

        content = "<p>" + "</p><p>".join(parts) + "</p>"
        if content != getattr(self, "_detail_html", ""):
            scroll = self.detail_panel.verticalScrollBar()
            value = scroll.value() if not _ else 0
            self.detail_panel.setHtml(content)
            self._detail_html = content
            scroll.setValue(value)

    def _review_row(self, row, _column):
        job = self._jobs_data[row]
        if _latest_movie([job]):
            self.open_result_review(job)
        else:
            self.app.open_tool("jobs")

    def _apply_readiness_strip(self, state: dict[str, Any]) -> None:
        dimensions = {item.get("id"): item for item in state.get("readiness_dimensions", [])}
        movie = state.get("movie_summary") or {}
        km = language() == "km"
        self.readiness_strip.setVisible(bool(dimensions))
        for key, pill in self.dimension_pills.items():
            item = dimensions.get(key)
            pill.setVisible(item is not None)
            if item is None:
                continue
            status = item["status"]
            title = item["title_km"] if km else item["title"]
            value = tr(status)
            if movie and key == "processing":
                completed = tr("completed") if km else "completed"
                value = f"{movie['processing_completed']}/{movie['processing_total']} {completed}"
            elif movie and key == "automated_quality":
                title = "គុណភាពភាពយន្ត" if km else "Movie Quality"
                review = tr("requires_review") if km else "requires review"
                value = f"{movie['quality_requires_review']} {review}"
                if status != "completed" and not movie["quality_requires_review"]:
                    value += f" · {tr(status)}"
            pill.setText(f"{title}: {value}")
            pill.setToolTip(f"{item['title_km'] if km else item['title']} · {item['summary']}\n{item['detail']}")
            self._style_pill(pill, status)

        self.movie_warning_counts.setVisible(bool(movie))
        self.movie_warning_counts.setText(" · ".join(
            f"{movie.get(key, 0)} {label_km if km else label}"
            for key, label, label_km in (
                ("total_delayed", "delayed", "ឃ្លាយឺត"),
                ("total_early", "early", "ឃ្លាមុនពេល"),
                ("total_overruns", "overruns", "ឃ្លាលើសពេល"),
                ("total_accelerated", "accelerated", "ឃ្លាបង្កើនល្បឿន"),
                ("total_flagged_translation", "translation flags", "សញ្ញាពិនិត្យការបកប្រែ"),
                ("total_flagged_transcription", "transcription flags", "សញ្ញាពិនិត្យការចម្លងសំឡេង"),
            )
        ))

    def apply_workflow_state(self, state: dict[str, Any]) -> None:
        """Render workflow state into readiness bar and workflow tree, preserving UI state."""
        self._update_todo(state)
        if state == self._workflow_state:
            self._show_details()
            return
        self._workflow_state = state

        # Update Section C readiness bar
        self._apply_readiness_strip(state)
        readiness = state.get("readiness") or {}
        for key, pill in self.readiness_pills.items():
            pill.setVisible(not state.get("readiness_dimensions"))
            info = readiness.get(key) if isinstance(readiness.get(key), dict) else {}
            st = str(info.get("status") or "pending")
            self._style_pill(pill, st)

        pct = int(state.get("overall_percent", 0))
        self.overall_progress.setValue(max(0, min(100, pct)))

        counts = state.get("counts") or {}
        self.readiness_counts.setWordWrap(True)
        self.readiness_counts.setText(
            f"{tr('failed')}: {counts.get('failed', 0)} · "
            f"{tr('requires_review')}: {counts.get('requires_review', 0)} · "
            f"{tr('completed')}: {counts.get('completed', 0)}/{counts.get('total_required', 0)} · "
            f"{tr('running')}: {counts.get('running', 0)} · "
            f"{tr('pending')}: {counts.get('pending', 0)} · "
            f"{tr('blocked')}: {counts.get('blocked', 0)} · "
            f"{tr('optional')}: {counts.get('optional', 0)}"
        )
        self.readiness_headline.setText(breakable(state.get("headline") or ""))

        explanation = str(state.get("readiness_explanation") or "").strip()
        self.overall_progress.setToolTip(explanation)
        self.readiness_box.setToolTip(explanation)
        has_incomplete = pct < 100 or bool(state.get("blocked_items")) or any(
            int(counts.get(k, 0) or 0) > 0 for k in ("blocked", "pending", "requires_review", "failed")
        )
        if explanation and has_incomplete:
            self.readiness_explanation_label.setText(f"{tr('next_action')} · {state['next_action']['detail']}")
            self.readiness_explanation_label.setVisible(True)
        else:
            self.readiness_explanation_label.setText("")
            self.readiness_explanation_label.setVisible(False)

        next_act = state.get("next_action") or {}
        self._next_action_id = str(next_act.get("action") or "setup")
        next_detail = next_act.get("detail") or ""
        self.btn_continue_workflow.setToolTip(
            f"{tr('next_action')}: {next_detail}" if next_detail else tr("continue_workflow")
        )

        # Preserve selection & vertical scroll position in workflow_tree
        vbar = self.workflow_tree.verticalScrollBar()
        saved_scroll = vbar.value()
        current_item = self.workflow_tree.currentItem()
        selected_id = current_item.data(0, Qt.UserRole) if current_item is not None else None

        self._building_tree = True
        self.workflow_tree.setUpdatesEnabled(False)
        try:
            self.workflow_tree.clear()
            item_by_id: dict[str, QTreeWidgetItem] = {}

            for group in state.get("groups") or []:
                g_item = self._make_tree_item(group)
                self.workflow_tree.addTopLevelItem(g_item)
                gid = group["id"]
                item_by_id[gid] = g_item
                self._attach_row_action(g_item, group)

                for child in group.get("children") or []:
                    c_item = self._make_tree_item(child)
                    g_item.addChild(c_item)
                    item_by_id[child["id"]] = c_item
                    self._attach_row_action(c_item, child)

                # Expand logic: honor manual user toggle first; default expand only for active/problematic groups
                if gid in self._user_expanded:
                    should_expand = self._user_expanded[gid]
                else:
                    should_expand = group.get("status") in ("running", "failed")
                g_item.setExpanded(bool(should_expand))

            if not selected_id:
                selected_id = "06_real_movie_testing"
            if selected_id in item_by_id:
                self.workflow_tree.setCurrentItem(item_by_id[selected_id])
        finally:
            self.workflow_tree.setUpdatesEnabled(True)
            self._building_tree = False

        vbar.setValue(min(saved_scroll, vbar.maximum()))
        self._show_details()

    def _make_tree_item(self, node: dict[str, Any]) -> QTreeWidgetItem:
        status = str(node.get("status") or "pending")
        progress = int(node.get("progress", 0))
        item = QTreeWidgetItem([
            str(node.get("number") or ""),
            str(node.get("title") or ""),
            tr(status),
            f"{progress}%",
            str(node.get("activity") or ""),
            str(node.get("result") or ""),
            str(node.get("duration") or ""),
            "",
        ])
        item.setData(0, Qt.UserRole, node.get("id"))
        item.setData(0, Qt.UserRole + 1, node.get("action") or "")
        item.setForeground(2, QBrush(QColor(_status_color(status))))
        return item

    def _attach_row_action(self, item: QTreeWidgetItem, node: dict[str, Any]) -> None:
        action = str(node.get("action") or "")
        if not action:
            return
        bar = QProgressBar()
        bar.setValue(int(node.get("progress", 0)))
        bar.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.workflow_tree.setItemWidget(item, 3, bar)
        if node.get("status") in ("running", "queued"):
            action = "open_jobs"
        elif action == "open_training" and node.get("status") == "blocked":
            action = "open_datasets"
        elif action == "setup" and node.get("status") == "completed":
            action = "verify"
        item.setData(0, Qt.UserRole + 1, action)
        item.setToolTip(1, node.get("result") or node.get("title"))
        label = tr(_ACTIONS.get(action.partition(":")[0], action))
        if action == "run_tests":
            label = tr("run_now") if language() == "km" else tr("run_all_tests")
        if action == "open_export" and node.get("status") == "completed":
            action, label = "show_packages", "ថតកញ្ចប់" if language() == "km" else "View packages"
            item.setData(0, Qt.UserRole + 1, action)
        btn = QPushButton(label)
        btn.setToolTip(node.get("result") or label)
        btn.setObjectName(f"row_action_{node.get('id', '')}")
        btn.setFixedHeight(30)
        btn.setStyleSheet(
            f"QPushButton {{ padding: 1px 8px; font-size: 13px; background-color: {COLORS['elevated']}; }}"
        )
        btn.clicked.connect(lambda _=False, a=action: self._dispatch_action(a))
        self.workflow_tree.setItemWidget(item, 7, btn)

    def _on_tree_expanded(self, item: QTreeWidgetItem) -> None:
        if not self._building_tree:
            tid = item.data(0, Qt.UserRole)
            if tid:
                self._user_expanded[str(tid)] = True

    def _on_tree_collapsed(self, item: QTreeWidgetItem) -> None:
        if not self._building_tree:
            tid = item.data(0, Qt.UserRole)
            if tid:
                self._user_expanded[str(tid)] = False

    def _on_tree_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        if item.childCount():
            return
        action = item.data(0, Qt.UserRole + 1)
        if action:
            self._dispatch_action(str(action))

    # --- Actions & background tasks --------------------------------------------------------------

    def _run_continue_workflow(self) -> None:
        action = self._next_action_id or "setup"
        self._workflow_chaining = action in ("setup", "setup_all", "run_tests", "tests", "docker_start", "start_docker")
        self._chained_actions = {action}
        self._dispatch_action(action)

    def _fix_continue(self):
        if self._next_action_id == "setup":
            self._run_setup_all(advance=True)
        else:
            self._run_continue_workflow()

    def _dispatch_action(self, action: str) -> None:
        if action.startswith("review_movie:"):
            folder = _outputs_root() / action.partition(":")[2]
            for job in self._jobs_data:
                if _latest_movie([job]) and folder.name.endswith("-" + job["id"]):
                    return self.open_result_review(job)
            return self.browse_outputs(folder)

        norm = (action or "").strip().lower()
        if norm == "verify":
            self._last_docker_check = 0.0
            self._hardware_data = {}
            self.refresh()
        elif norm in ("setup", "setup_all"):
            self._run_setup_all()
        elif norm in ("run_tests", "tests"):
            self._run_all_tests()
        elif norm in ("docker_start", "start_docker"):
            self._run_docker_action("up")
        elif norm in ("docker_stop", "stop_docker"):
            self._run_docker_action("down")
        elif norm in ("docker_restart", "restart_docker"):
            self._run_docker_action("restart")
        elif norm in ("gpu_check", "verify_gpu", "gpu_setup"):
            self._run_docker_action("gpu_check")
        elif norm in ("download_models",):
            self.app.open_tool("models")
        elif norm == "show_packages":
            folder = _outputs_root() / "packages"
            if not folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                self.app.open_tool("reports")
        elif norm in ("open_export",):
            self.app.open_tool("reports")
        elif norm in ("import_modern_movie", "import_movie"):
            self._import_modern_movie()
        elif norm in ("test_movie", "movie", "open_movie"):
            self.app.open_tool("movie")
        elif norm in ("review_results", "review"):
            self.open_result_review()
        elif norm.startswith("open_"):
            self.app.open_tool(norm[len("open_"):])
        elif norm in (
            "models", "datasets", "training", "optimization", "optimize",
            "translation", "voice", "asr", "speaker", "audio",
            "evaluation", "benchmarks", "reports", "jobs", "settings", "gemini",
        ):
            self.app.open_tool(norm)
        else:
            self.refresh()

    def _import_modern_movie(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            tr("import_modern_movie"),
            str(Path.home()),
            "Video Files (*.mp4 *.mkv *.webm);;All Files (*)",
        )
        if not file_path:
            return
        if not self.btn_import.isEnabled():
            return
        self.btn_import.setEnabled(False)

        def work(_emit):
            import sys
            from desktop.proc import run_hidden
            command = ("import sys,json; from shadow.test_media import import_local; "
                       "print(json.dumps(import_local(sys.argv[1], category='modern_movie')))")
            res = run_hidden([sys.executable, "-c", command, file_path], cwd=_PROJECT_ROOT,
                             env={**os.environ, "SHADOW_DATA": str(_data_root())}, timeout=None)
            if res.returncode:
                raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr else tr("error"))
            return json.loads(res.stdout)["path"]

        def done(path, err):
            self.btn_import.setEnabled(True)
            if err:
                return self.app.notify_error(err)
            self.app.open_tool("movie").page.form.inputs["input"].setText(path)
            self.app.notify(f"{tr('saved_to')}: {path}")
            self.refresh()
        self._run_bg(work, done)

    def _movie_history(self):
        def loaded(jobs):
            menu = QMenu(self)
            menu.setAttribute(Qt.WA_DeleteOnClose)
            for job in jobs:
                if _latest_movie([job]):
                    name = Path(job["params"]["input"]).name
                    menu.addAction(f"{name} · {job['id']}", lambda _=False, j=job: self.open_result_review(j))
            menu.addSeparator()
            menu.addAction(tr("output_run"), self.browse_outputs)
            menu.popup(self.btn_history.mapToGlobal(self.btn_history.rect().bottomLeft()))
        self.app.api.get("/jobs", loaded, lambda _err: self.browse_outputs(), self,
                         type="movie", status="completed", limit=500)

    def open_result_review(self, job=None):
        job = job or _latest_movie(self._jobs_data)
        if job:
            try:
                from desktop.review import open_review
            except ImportError as error:
                self._append_log(f"[ERROR] {error}")
            else:
                return open_review(self.app, job)
        return self.browse_outputs()

    def browse_outputs(self, initial_dir: Path | None = None) -> ResultReviewDialog:
        dialog = ResultReviewDialog(self, initial_dir=initial_dir)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        return dialog

    def _run_bg(self, work, on_done, on_progress=None) -> None:
        signals = _BgSignals()
        self._bg_signals.append(signals)

        def _cleanup(result, err):
            if signals in self._bg_signals:
                self._bg_signals.remove(signals)
            if not self._shutting_down:
                on_done(result, err)

        def _progress(item):
            if not self._shutting_down:
                on_progress(item)

        signals.finished.connect(_cleanup)
        if on_progress is not None:
            signals.progress.connect(_progress)
        self._bg_pool.start(_BgTask(work, signals))

    def _append_log(self, line: str) -> None:
        if not line:
            return
        clean = redact_secrets(str(line).rstrip())
        if not clean:
            return
        self.log_viewer.append_log_text(clean)

    def _run_setup_all(self, _checked=False, *, advance=False) -> None:
        docker_ctrl = _import_docker_ctrl()
        if docker_ctrl is None or not hasattr(docker_ctrl, "run_setup_steps"):
            self.app.notify(tr("docker_unavailable"))
            return
        if self._bg_busy:
            return
        self._bg_busy = True
        self._ensure_drawer_open(tab_index=0)
        self._append_log("[INFO] Starting 10-step Environment Setup…")
        profile = self._worker_profile()

        def _work(emit):
            return docker_ctrl.run_setup_steps(profile=profile, on_step=emit)

        def _prog(step):
            if isinstance(step, dict):
                self._append_log(
                    f"[{str(step.get('status', 'info')).upper()}] Step {step.get('index', '?')}: "
                    f"{step.get('name', '')} — {step.get('detail', '')}"
                )

        def _done(_result, err):
            self._bg_busy = False
            if err:
                self._workflow_chaining = False
                self._append_log(f"[ERROR] Setup failed: {err}")
                self.app.notify_error(err)
            else:
                failures = [step["detail"] for step in _result if step["status"] == "failed"]
                if failures:
                    self._workflow_chaining = False
                    self.app.notify_error(failures[0])
                    self.refresh()
                    return
                self._continue_after_setup = advance
                self._append_log("[INFO] Environment Setup finished.")
                self.app.notify(tr("done"))
            self.refresh()

        self._run_bg(_work, _done, _prog)

    def _run_all_tests(self) -> None:
        docker_ctrl = _import_docker_ctrl()
        if docker_ctrl is None or not hasattr(docker_ctrl, "run_test_suite"):
            self.app.notify(tr("docker_unavailable"))
            return
        if self._bg_busy:
            return
        self._bg_busy = True
        self._ensure_drawer_open(tab_index=0)
        self._append_log("[INFO] Running test suite (all)…")

        def _work(emit):
            result = docker_ctrl.run_test_suite(group="all", on_line=emit)
            path = _data_root() / "reports" / "pytest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            summary = {k: result[k] for k in ("ok", "passed", "failed", "skipped", "elapsed_s")}
            summary["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
            path.write_text(json.dumps(summary, indent=2), encoding="utf8")
            return result

        def _done(result, err):
            self._bg_busy = False
            if err:
                self._workflow_chaining = False
                self._append_log(f"[ERROR] Test run failed: {err}")
                self.app.notify_error(err)
            elif isinstance(result, dict):
                if not result.get("ok"):
                    self._workflow_chaining = False
                self._append_log(
                    f"[INFO] Tests finished: passed={result.get('passed', 0)}, "
                    f"failed={result.get('failed', 0)}, skipped={result.get('skipped', 0)}"
                )
            self.refresh()

        self._run_bg(_work, _done, self._append_log)

    def _worker_profile(self):
        return "gpu" if any(c.get("service") == "worker-gpu" and c.get("state") == "running"
                            for c in self._docker_info.get("containers", [])) else "cpu"

    def _run_docker_action(self, action: str) -> None:
        profile = self._worker_profile()
        docker_ctrl = _import_docker_ctrl()
        if docker_ctrl is None or not hasattr(docker_ctrl, "compose_action"):
            self.app.notify(tr("docker_unavailable"))
            return
        if self._bg_busy:
            return
        self._bg_busy = True
        self._ensure_drawer_open(tab_index=0)
        self._append_log(f"[INFO] Docker action: {action}…")

        def _work(emit):
            return docker_ctrl.compose_action(action, profile=profile, on_line=emit)

        def _done(result, err):
            self._bg_busy = False
            if err:
                self._append_log(f"[ERROR] Docker {action} error: {err}")
                self.app.notify_error(err)
            elif isinstance(result, dict):
                status = "OK" if result.get("ok") else f"rc={result.get('returncode')}"
                self._append_log(f"[INFO] Docker {action}: {status}")
            self._last_docker_check = 0.0
            self.refresh()

        self._run_bg(_work, _done, self._append_log)

    # --- Bottom Drawer helpers -------------------------------------------------------------------

    def toggle_drawer(self) -> None:
        self._drawer_expanded = not self._drawer_expanded
        self.drawer_tabs.setVisible(self._drawer_expanded)
        if self._drawer_expanded:
            self.btn_toggle_drawer.setText(f"▾ {tr('toggle_drawer').replace('&', '&&')}")
            self.drawer_frame.setMaximumHeight(16777215)
            self.splitter.setSizes(self._last_drawer_sizes)
        else:
            sizes = self.splitter.sizes()
            if len(sizes) == 2 and sizes[1] > 40:
                self._last_drawer_sizes = sizes
            self.btn_toggle_drawer.setText(f"▸ {tr('toggle_drawer').replace('&', '&&')}")
            self.drawer_frame.setMaximumHeight(max(42, self.btn_toggle_drawer.sizeHint().height() + 14))

    def _ensure_drawer_open(self, tab_index: int = 0) -> None:
        if not self._drawer_expanded:
            self.toggle_drawer()
        self.drawer_tabs.setCurrentIndex(tab_index)

    def _update_todo(self, state: dict[str, Any]) -> None:
        items = workflow.open_items(state, language() == "km")
        if not state.get("groups"):
            return
        lines = [f"{tr('tab_todo')}: {len(items)}", ""]
        for item in items:
            lines.append(f"{item['no']}  {item['title']}  [{tr(item['status'])}]")
            lines.append(f"      {_localized_detail(item['reason'])}")
            if item["next"]:
                lines.append(f"      -> {item['next']}")
        history = workflow.record_status_changes(state, _data_root() / "reports")
        if history:
            lines += ["", f"{tr('status_history')} (reports/status_history.log)", *reversed(history)]
        text = redact_secrets("\n".join(lines))
        if text != self.todo_view.toPlainText():
            self.todo_view.set_log_text(text)

    def _copy_logs(self) -> None:
        QApplication.clipboard().setText(self.log_viewer.toPlainText())
        self.app.notify(tr("copied"))

    def _clear_logs(self) -> None:
        self.log_viewer.clear_logs()

    def _append_job_log(self, sig: tuple, line: str) -> None:
        if sig in self._log_seen:
            return
        self._log_seen.add(sig)
        self._log_seen_order.append(sig)
        if len(self._log_seen_order) > self._log_seen_max:
            self._log_seen.discard(self._log_seen_order.popleft())
        self._append_log(line)

    def _ingest_job_logs(self) -> None:
        for job in reversed(self._jobs_data[:12]):
            if not isinstance(job, dict):
                continue
            jid = str(job.get("id") or "")
            st = str(job.get("status") or "")
            stage = str(job.get("stage") or "")
            msg = str(job.get("error") or (job.get("message") if st != "completed" else "") or "")
            lvl = "ERROR" if st == "failed" else ("WARNING" if st in ("paused", "cancelled") else "INFO")
            self._append_job_log(("status", jid, st, stage, msg),
                                 f"[{lvl}] job={jid} ({job.get('type', '')}) {st} {stage} {msg}".strip())

    def _refresh_worker_logs(self) -> None:
        jobs = [job for job in self._jobs_data if isinstance(job, dict) and job.get("id")]
        if not jobs:
            return
        active_states = ("preparing", "running", "pausing", "cancelling")
        current = next((job for job in jobs if job.get("status") in active_states), jobs[0])
        job_id = current["id"]

        def append_logs(entries):
            if self._shutting_down or not isinstance(entries, list):
                return
            for entry in entries:
                level = entry.get("level", "info").upper()
                message = entry.get("message", "")
                stamp = entry.get("ts")
                self._append_job_log(("worker", job_id, stamp, level, message),
                                     f"[{level}] {when(stamp)} job={job_id} {message}")

        self.app.api.get(f"/jobs/{job_id}/logs", append_logs, lambda _err: None, self, limit=80)

    def _update_latest_results(self) -> None:
        rows = self._jobs_data[:15]
        self.results_table.setRowCount(len(rows))
        for r, job in enumerate(rows):
            if not isinstance(job, dict):
                continue
            self.results_table.setItem(r, 0, QTableWidgetItem(str(job.get("id") or "")))
            self.results_table.setItem(r, 1, QTableWidgetItem(str(job.get("type") or "")))
            st = str(job.get("status") or "")
            st_item = QTableWidgetItem(tr(st))
            st_item.setForeground(QBrush(QColor(_status_color(st))))
            self.results_table.setItem(r, 2, st_item)
            self.results_table.setItem(r, 3, QTableWidgetItem(str(job.get("stage") or "")))
            self.results_table.setItem(r, 4, QTableWidgetItem(when(job.get("created_at"))))

    def shutdown(self) -> None:
        self._shutting_down = True
        self._recheck = False
        self._bg_pool.clear()
        self._bg_pool.waitForDone(2000)
