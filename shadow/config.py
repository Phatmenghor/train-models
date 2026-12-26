"""Paths, settings and hardware profiles. Every module takes its locations from here."""
from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SHADOW_DATA", ROOT / "data")).resolve()

MODELS = DATA / "models"
DATASETS = DATA / "datasets"
CHECKPOINTS = DATA / "checkpoints"
JOBS = DATA / "jobs"
OUTPUTS = DATA / "outputs"
INPUTS = DATA / "inputs"
REPORTS = DATA / "reports"
LOGS = DATA / "logs"
DB_PATH = Path(os.environ.get("SHADOW_DB", DATA / "db" / "shadow.sqlite3"))
CATALOG = Path(os.environ.get("SHADOW_CATALOG", ROOT / "config" / "models.yaml"))


def ensure_dirs() -> None:
    for directory in (MODELS, DATASETS, CHECKPOINTS, JOBS, OUTPUTS, INPUTS, REPORTS, LOGS, DB_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)


def is_offline() -> bool:
    """Return True when strict offline mode is enabled via environment variables."""
    return any(
        os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on")
        for var in ("SHADOW_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def is_offline_inference() -> bool:
    """Return True when inference must stay strictly local-only (default: True unless SHADOW_OFFLINE_INFERENCE=0)."""
    value = os.environ.get("SHADOW_OFFLINE_INFERENCE")
    if value is not None and value.strip():
        return value.strip().lower() not in ("0", "false", "no", "off")
    return True


@dataclass(frozen=True)
class Profile:
    name: str
    asr_model: str
    translate_model: str
    voice_model: str
    separation_model: str | None  # None: duck the original track instead of separating it
    threads: int
    beam_size: int
    context_lines: int
    compute_type: str = "int8"

    def to_dict(self) -> dict:
        return asdict(self)


# Hy-MT2 (context and duration aware, needs llama-cpp-python) is the default translator. On the
# 15-minute test movie it left far fewer timing faults and mistranslations than NLLB. ultralite keeps
# NLLB (non-commercial licence) for its smaller footprint. M2M100's Khmer was unusable
# (docs/BENCHMARKS.md).
# Model ids refer to config/models.yaml. RAM targets are design targets, not guarantees:
# only the figures in docs/BENCHMARKS.md were measured.
PROFILES: dict[str, Profile] = {
    "ultralite": Profile("ultralite", "asr-whisper-base", "mt-nllb-600m", "tts-mms-khm", None, 2, 1, 0),
    "lite": Profile("lite", "asr-whisper-small", "mt-hymt2-1.8b-gguf", "tts-mms-khm", None, 4, 2, 0),
    "standard": Profile("standard", "asr-whisper-small", "mt-hymt2-1.8b-gguf", "tts-mms-khm", "sep-spleeter", 4, 4, 2),
    "performance": Profile("performance", "asr-whisper-small", "mt-hymt2-1.8b-gguf", "tts-khm-female-vits",
                           "sep-spleeter", 8, 4, 3, "int8"),
    "professional": Profile("professional", "asr-whisper-large-v3-turbo", "mt-hymt2-1.8b-gguf", "tts-mms-khm",
                            "sep-spleeter", 8, 5, 4),
}


def get_profile(name: str | None = None) -> Profile:
    name = name or os.environ.get("SHADOW_PROFILE", "lite")
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}. Choose one of {sorted(PROFILES)}.")
    return PROFILES[name]


def safe_path(path: str | os.PathLike, *, roots: tuple[Path, ...] | None = None) -> Path:
    """Resolve a user-supplied path and refuse anything outside the allowed roots."""
    roots = roots or (DATA,)
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = DATA / candidate
    candidate = candidate.resolve()
    if not any(candidate == root.resolve() or candidate.is_relative_to(root.resolve()) for root in roots):
        raise ValueError(f"Path is outside the allowed folders: {path}")
    return candidate


def unique_path(path: Path) -> Path:
    """Never overwrite: name.ext, name (2).ext, ..."""
    if not path.exists():
        return path
    for index in range(2, 10_000):
        candidate = path.with_name(f"{path.stem} ({index}){path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
