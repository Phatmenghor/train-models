"""Portable model packages: everything a later application needs to run one component."""
from __future__ import annotations

import hashlib
import json
import platform
import zipfile
from importlib import metadata
from pathlib import Path

import yaml

from shadow import __version__, config, jobs, registry

COMPONENTS = ("asr", "speaker", "audio", "translate", "voice")
BUNDLE_TIERS = ("lite", "standard", "performance")
REQUIREMENTS = {
    "faster-whisper": ("faster-whisper", "ctranslate2", "numpy", "soundfile", "opencc-python-reimplemented"),
    "ct2-translation": ("ctranslate2", "transformers", "sentencepiece", "opencc-python-reimplemented"),
    "hf-translation": ("torch", "transformers", "sentencepiece", "opencc-python-reimplemented"),
    "llama-translation": ("llama-cpp-python",),
    "vits": ("torch","transformers", "soundfile", "numpy"),
    "vits-onnx": ("onnxruntime", "transformers", "soundfile", "numpy"),
    "vits-onnx-graphemes": ("onnxruntime", "soundfile", "numpy"),
    "sherpa-diarization": ("sherpa-onnx", "soundfile", "numpy"),
    "sherpa-separation": ("sherpa-onnx", "soundfile", "numpy"),
}
# The adapter code and the few modules it imports, copied so the package runs on its own.
ADAPTER_SOURCES = ["__init__.py", "components/__init__.py", "components/base.py", "text/__init__.py",
                   "text/chinese.py", "text/khmer.py", "config.py", "db.py", "jobs.py", "registry.py"]
ADAPTER_FILES = {"faster-whisper": "asr", "ct2-translation": "translate", "hf-translation": "translate",
                 "vits": "voice", "vits-onnx": "voice", "vits-onnx-graphemes": "voice",
                 "sherpa-diarization": "speaker", "sherpa-separation": "audio"}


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


def _export_model_files(directory: Path) -> list[Path]:
    """Return manifest-verified files to export, always excluding `.cache` entries."""
    manifest_path = directory / registry.MANIFEST
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = (
            manifest.get("files")
            if isinstance(manifest, dict) and isinstance(manifest.get("files"), dict)
            else manifest
        )
        if isinstance(entries, dict):
            files: list[Path] = []
            for rel in sorted(entries):
                rel_path = Path(rel)
                if ".cache" in rel_path.parts:
                    continue
                candidate = directory / rel_path
                if candidate.is_file():
                    files.append(candidate)
            return files
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file()
        and p.name != registry.MANIFEST
        and ".cache" not in p.parts
        and not any(part.startswith(".") for part in p.relative_to(directory).parts)
    )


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
        for path in _export_model_files(directory):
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


BUNDLE_INTEGRATION = """# Integrating Shadow AI Studio Tier Bundle ({tier})

Package format 1 (multi-model tier bundle). All models run 100% offline.

1. Verify every file matches `checksums.sha256`.
2. Install inference-only dependencies from `requirements.txt` (Python {python}).
3. Put `adapter/` on `PYTHONPATH`, set `SHADOW_DATA` to a writable folder, and set `SHADOW_OFFLINE=1`.
4. Register the bundled models from `models/<id>` and instantiate components:

```python
import json
from pathlib import Path
from shadow import registry
from shadow.components import create

meta = json.loads(Path("metadata.json").read_text(encoding="utf-8"))
for item in meta["models"]:
    registry.register_local(item["id"], Path(item["path"]), item["meta"])

# Example:
{examples}
```

Included models:
{model_list}

Read `LICENSES.txt` before shipping.
"""


def _bundle_model_ids(tier: str, model_ids: list[str] | None) -> list[str]:
    if model_ids is not None:
        selected: list[str] = []
        for mid in model_ids:
            if mid and mid not in selected:
                selected.append(mid)
        if not selected:
            raise ValueError("model_ids must contain at least one model id")
        return selected
    profile = config.get_profile(tier)
    selected = [m for m in (profile.asr_model, profile.translate_model, profile.voice_model,
                            profile.separation_model) if m]
    try:
        registry.get("spk-diarization")
        if "spk-diarization" not in selected:
            selected.append("spk-diarization")
    except registry.ModelNotInstalled:
        pass
    return selected


def export_bundle(tier: str, model_ids: list[str] | None = None) -> Path:
    """Create a self-contained portable inference bundle zip for a hardware tier."""
    if tier not in BUNDLE_TIERS:
        raise ValueError(f"Unsupported bundle tier {tier!r}. Choose one of {BUNDLE_TIERS}.")
    selected_ids = _bundle_model_ids(tier, model_ids)
    models_data: list[dict] = []
    for model_id in selected_ids:
        model = registry.get(model_id)
        meta, component = model["meta"], model["component"]
        if component not in COMPONENTS:
            raise ValueError(f"{model_id} does not declare a valid inference component")
        if meta.get("adapter") not in REQUIREMENTS:
            raise ValueError(f"{model_id} has no inference adapter, so it cannot be bundled")
        check = registry.verify(model_id)
        if not check["ok"]:
            raise RuntimeError(f"Refusing to export {model_id!r}, files changed since install: {check['bad']}")
        models_data.append(model)

    target = config.unique_path(config.OUTPUTS / "packages" / f"shadow-bundle-{tier}.zip")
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

        adapter_modules: list[str] = []
        req_names: list[str] = []
        license_blocks: list[str] = []
        catalog_subset: dict[str, dict] = {}
        meta_models: list[dict] = []
        example_lines: list[str] = []
        model_list_lines: list[str] = []

        for model in models_data:
            model_id = model["id"]
            meta = model["meta"]
            component = model["component"]
            directory = Path(model["directory"])
            for path in _export_model_files(directory):
                add_file(f"models/{model_id}/{path.relative_to(directory).as_posix()}", path)

            adapter_key = meta["adapter"]
            adapter_rel = f"components/{'llm_translate' if adapter_key == 'llama-translation' else ADAPTER_FILES[adapter_key]}.py"
            if adapter_rel not in adapter_modules:
                adapter_modules.append(adapter_rel)
            for pkg in REQUIREMENTS[adapter_key]:
                if pkg not in req_names:
                    req_names.append(pkg)

            catalog_subset[model_id] = meta
            meta_models.append({
                "id": model_id,
                "component": component,
                "revision": model["revision"],
                "size_bytes": model["size_bytes"],
                "approval": model["approval"],
                "path": f"models/{model_id}",
                "meta": meta,
            })
            commercial = "yes" if meta.get("commercial_use") else "NO or unknown"
            license_blocks.append(
                f"Model: {model_id} ({component})\n"
                f"License: {meta.get('license', 'unknown')}\n"
                f"Commercial use: {commercial}\n"
                f"Source: {meta.get('repo') or meta.get('homepage', 'local training')}\n"
                f"{meta.get('license_note', '')}\n"
            )
            example_lines.append(f'with create("{model_id}") as {component}:\n    {CALLS[component].replace("component.", f"{component}.")}')
            model_list_lines.append(
                f"- `{model_id}` ({component}, license: {meta.get('license', 'unknown')}, approval: {model['approval']})"
            )

        source_root = config.ROOT / "shadow"
        for relative in [*ADAPTER_SOURCES, *adapter_modules]:
            add_file(f"adapter/shadow/{relative}", source_root / relative)
        add_text("adapter/config/models.yaml", yaml.safe_dump({"models": catalog_subset}, sort_keys=False, allow_unicode=True))

        for base_pkg in ("psutil", "pyyaml"):
            if base_pkg not in req_names:
                req_names.append(base_pkg)
        add_text("requirements.txt", "\n".join(_versions(tuple(req_names))) + "\n")

        from shadow.components.voice import VOICE_PROFILES

        add_text("voice_profiles.json", json.dumps(VOICE_PROFILES, ensure_ascii=False, indent=2))
        add_text("LICENSES.txt", "\n---\n".join(license_blocks))
        add_text("metadata.json", json.dumps({
            "package_format": 1,
            "bundle_type": "tier",
            "tier": tier,
            "studio_version": __version__,
            "profile": config.get_profile(tier).to_dict(),
            "runtime": {"python": platform.python_version(), "arch": platform.machine()},
            "models": meta_models,
        }, ensure_ascii=False, indent=2))
        add_text("INTEGRATION.md", BUNDLE_INTEGRATION.format(
            tier=tier,
            python=platform.python_version(),
            examples="\n".join(example_lines),
            model_list="\n".join(model_list_lines),
        ))
        bundle.writestr("checksums.sha256", "\n".join(sums) + "\n")
    partial.replace(target)
    return target


@jobs.handler("export_bundle")
def export_bundle_job(context: jobs.JobContext, params: dict) -> dict:
    tier = params["tier"]
    context.progress(0.05, "export_bundle", f"Exporting {tier} bundle")
    target = export_bundle(tier, params.get("model_ids"))
    return {"bundle": target.relative_to(config.DATA).as_posix(), "tier": tier, "size_bytes": target.stat().st_size}
