"""Portable model packages: everything a later application needs to run one component."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import zipfile
from importlib import metadata
from pathlib import Path

from shadow import __version__, config, jobs, registry

COMPONENTS = ("asr", "speaker", "audio", "translate", "voice")
REQUIREMENTS = {
    "faster-whisper": ("faster-whisper", "ctranslate2", "numpy", "soundfile", "opencc-python-reimplemented"),
    "ct2-translation": ("ctranslate2", "transformers", "sentencepiece", "opencc-python-reimplemented"),
    "hf-translation": ("torch", "transformers", "sentencepiece", "opencc-python-reimplemented"),
    "llama-translation": ("llama-cpp-python",),
    "vits": ("torch","transformers", "soundfile", "numpy"),
    "sherpa-diarization": ("sherpa-onnx", "soundfile", "numpy"),
    "sherpa-separation": ("sherpa-onnx", "soundfile", "numpy"),
}
# The adapter code and the few modules it imports, copied so the package runs on its own.
ADAPTER_SOURCES = ["__init__.py", "components/__init__.py", "components/base.py", "text/__init__.py",
                   "text/chinese.py", "text/khmer.py", "config.py", "db.py", "jobs.py", "registry.py"]
ADAPTER_FILES = {"faster-whisper": "asr", "ct2-translation": "translate", "hf-translation": "translate",
                 "vits": "voice", "sherpa-diarization": "speaker", "sherpa-separation": "audio"}


def _versions(names: tuple[str, ...]) -> list[str]:
    pinned = []
    for name in names:
        try:
            pinned.append(f"{name}=={metadata.version(name).split('+')[0]}")
        except metadata.PackageNotFoundError:
            pinned.append(name)
    return pinned


def _reports(model_id: str) -> list[Path]:
    """Quality and benchmark reports that mention this exact model."""
    found = []
    for path in sorted(config.REPORTS.rglob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(report, dict):
            continue
        if report.get("model_id") == model_id or any(
                r.get("model_id") == model_id for r in report.get("results", []) if isinstance(r, dict)):
            found.append(path)
    return found


INTEGRATION = """# Integrating {model_id} ({component})

Package format 1. The adapter interface is stable within a package format version.

1. Verify: every file must match `checksums.sha256`.
2. Install `requirements.txt` (Python {python}).
3. Put `adapter/` on `PYTHONPATH`, set `SHADOW_DATA` to a writable folder, then:

```python
from pathlib import Path
from shadow import registry
from shadow.components import create

registry.register_local("{model_id}", Path("model"), __import__("json").load(open("metadata.json"))["meta"])
with create("{model_id}") as component:
    {call}
```

License: **{license}**. Commercial use: {commercial}. Read `LICENSE.txt` before shipping.
Approval status at export: **{approval}**.

On Linux set MALLOC_TRIM_THRESHOLD_=100000; without it the voice model used about 5 GB instead of 0.6 GB.
"""

CALLS = {
    "asr": 'segments = component.transcribe(Path("speech_16k_mono.wav"))  # [{start, end, zh, words, flags}]',
    "translate": 'khmer = component.translate(["你好。"])  # list[str], one per input line',
    "voice": 'component.synthesize("សួស្តី", Path("out.wav"))  # mono WAV',
    "speaker": 'turns = component.diarize(Path("speech_16k_mono.wav"))  # [{start, end, speaker}]',
    "audio": 'component.separate(Path("mix.wav"), Path("background.wav"), Path("dialogue.wav"))',
}


def package(model_id: str) -> Path:
    model = registry.get(model_id)
    meta, component = model["meta"], model["component"]
    if component not in COMPONENTS:
        raise ValueError(f"{model_id} does not declare which component it belongs to")
    if meta.get("adapter") not in REQUIREMENTS:
        raise ValueError(f"{model_id} has no inference adapter, so it cannot be packaged")
    check = registry.verify(model_id)
    if not check["ok"]:
        raise RuntimeError(f"Refusing to export, files changed since install: {check['bad']}")
    target = config.unique_path(config.OUTPUTS / "packages" / f"shadow-{component}-{model_id}-{model['revision']}.zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    sums: list[str] = []

    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as bundle:
        def add_file(name: str, path: Path) -> None:
            digest = hashlib.sha256()
            with path.open("rb") as source, bundle.open(name, "w", force_zip64=True) as sink:
                while block := source.read(1 << 20):
                    digest.update(block)
                    sink.write(block)
            sums.append(f"{digest.hexdigest()}  {name}")

        def add_text(name: str, text: str) -> None:
            data = text.encode("utf-8")
            bundle.writestr(name, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")

        directory = Path(model["directory"])
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name != registry.MANIFEST:
                add_file(f"model/{path.relative_to(directory).as_posix()}", path)
        source_root = config.ROOT / "shadow"
        adapter = f"components/{'llm_translate' if meta['adapter'] == 'llama-translation' else ADAPTER_FILES[meta['adapter']]}.py"
        for relative in [*ADAPTER_SOURCES, adapter]:
            add_file(f"adapter/shadow/{relative}", source_root / relative)
        add_file("adapter/config/models.yaml", config.CATALOG)
        add_text("requirements.txt", "\n".join([*_versions(REQUIREMENTS[meta["adapter"]]), "psutil", "pyyaml"]) + "\n")
        if component == "voice":
            from shadow.components.voice import VOICE_PROFILES

            add_text("voice_profiles.json", json.dumps(VOICE_PROFILES, ensure_ascii=False, indent=2))
        add_text("LICENSE.txt", f"License: {meta.get('license', 'unknown')}\nSource: "
                 f"{meta.get('repo') or meta.get('homepage', 'local training')}\n{meta.get('license_note', '')}\n")
        reports = _reports(model_id)
        for path in reports:
            add_file(f"reports/{path.name}", path)
        add_text("metadata.json", json.dumps(
            {"package_format": 1, "studio_version": __version__, "id": model_id, "component": component,
             "revision": model["revision"], "size_bytes": model["size_bytes"], "approval": model["approval"],
             "runtime": {"python": platform.python_version(), "arch": platform.machine()},
             "reports": [p.name for p in reports], "meta": meta}, ensure_ascii=False, indent=2))
        add_text("INTEGRATION.md", INTEGRATION.format(
            model_id=model_id, component=component, python=platform.python_version(), call=CALLS[component],
            license=meta.get("license", "unknown"), commercial="yes" if meta.get("commercial_use") else "NO or unknown",
            approval=model["approval"]))
        bundle.writestr("checksums.sha256", "\n".join(sums) + "\n")
    partial.replace(target)
    return target


@jobs.handler("export_package")
def export_job(context: jobs.JobContext, params: dict) -> dict:
    context.progress(0.05, "export", params["model_id"])
    target = package(params["model_id"])
    return {"package": target.relative_to(config.DATA).as_posix(), "size_bytes": target.stat().st_size}
