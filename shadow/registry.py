"""Model catalog and registry: download (resumable), checksum, verify, approve, roll back, export, import.

Catalog entries (config/models.yaml) describe what can be installed. The `models` table records
what is installed, one row per (id, revision); exactly one revision per id is active.
"""
from __future__ import annotations

import json
import shutil
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import yaml

from shadow import config, db, jobs

MANIFEST = "shadow_manifest.json"
MAX_ARCHIVE_BYTES = 20 * 2**30

db.ensure_schema(
    """
    CREATE TABLE IF NOT EXISTS models (
        id TEXT NOT NULL, revision TEXT NOT NULL, component TEXT NOT NULL, path TEXT NOT NULL,
        size_bytes INTEGER NOT NULL, meta TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
        approval TEXT NOT NULL DEFAULT 'unapproved', approval_report TEXT, added_at REAL NOT NULL,
        PRIMARY KEY (id, revision)
    );
    """
)


class ModelNotInstalled(RuntimeError):
    def __init__(self, model_id: str):
        super().__init__(f"Model {model_id!r} is not installed. Run: shadow models download {model_id}")
        self.model_id = model_id


def catalog() -> dict[str, dict]:
    with open(config.CATALOG, encoding="utf-8") as handle:
        return yaml.safe_load(handle)["models"]


def _sha256(path: Path) -> str:
    return config.sha256_file(path)


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*")
                  if p.is_file() and p.name != MANIFEST and ".cache" not in p.parts)


def _write_manifest(directory: Path) -> dict:
    manifest = {p.relative_to(directory).as_posix(): {"size": p.stat().st_size, "sha256": _sha256(p)}
                for p in _files(directory)}
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _register(model_id: str, revision: str, directory: Path, meta: dict) -> dict:
    manifest = _write_manifest(directory)
    size = sum(entry["size"] for entry in manifest.values())
    with db.session() as connection:
        connection.execute("UPDATE models SET active=0 WHERE id=?", (model_id,))
        connection.execute(
            "INSERT OR REPLACE INTO models(id,revision,component,path,size_bytes,meta,active,added_at)"
            " VALUES(?,?,?,?,?,?,1,?)",
            (model_id, revision, meta.get("component", "custom"), directory.relative_to(config.MODELS).as_posix(),
             size, json.dumps(meta), time.time()))
    return get(model_id)


def _row(row) -> dict:
    model = dict(row)
    model["meta"] = json.loads(model["meta"])
    model["directory"] = str(config.MODELS / model["path"])
    return model


def get(model_id: str) -> dict:
    with db.session() as connection:
        row = connection.execute("SELECT * FROM models WHERE id=? AND active=1", (model_id,)).fetchone()
    if row is None or not (config.MODELS / row["path"]).is_dir():
        raise ModelNotInstalled(model_id)
    return _row(row)


def path_of(model_id: str) -> Path:
    return Path(get(model_id)["directory"])


def installed() -> list[dict]:
    with db.session() as connection:
        rows = connection.execute("SELECT * FROM models ORDER BY component, id, added_at").fetchall()
    return [_row(row) for row in rows]


def overview() -> list[dict]:
    """Catalog entries merged with what is installed, for the UI."""
    present = {m["id"]: m for m in installed() if m["active"]}
    entries = []
    for model_id, meta in catalog().items():
        entries.append({"id": model_id, **meta, "installed": model_id in present,
                        "size_bytes": present.get(model_id, {}).get("size_bytes"),
                        "revision_installed": present.get(model_id, {}).get("revision"),
                        "approval": present.get(model_id, {}).get("approval", "unapproved")})
    for model_id, model in present.items():
        if model_id not in catalog():
            entries.append({"id": model_id, **model["meta"], "installed": True, "size_bytes": model["size_bytes"],
                            "revision_installed": model["revision"], "approval": model["approval"]})
    return entries


def _fetch_url(url: str, target: Path, progress=None) -> None:
    """HTTP download that resumes from a .part file."""
    if config.is_offline():
        raise RuntimeError(f"Offline mode is active (SHADOW_OFFLINE=1); refusing external download from {url}")
    if not url.startswith("https://"):
        raise ValueError(f"Refusing a non-HTTPS model source: {url}")
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "shadow-ai-studio"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code != 416:
            raise
        partial.replace(target)
        return
    with response:
        resumed = response.status == 206
        total = int(response.headers.get("Content-Length", 0)) + (offset if resumed else 0)
        done = offset if resumed else 0
        with partial.open("ab" if resumed else "wb") as handle:
            while block := response.read(1 << 20):
                handle.write(block)
                done += len(block)
                if progress and total:
                    progress(done / total)
    if total and done < total:  # a dropped connection ends the stream without an error
        raise OSError(f"Download stopped at {done} of {total} bytes; run it again to resume")
    partial.replace(target)


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract zip/tar, rejecting links, absolute paths, traversal and oversized content."""
    def validate(name: str) -> None:
        pure = PurePosixPath(name.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
            raise ValueError(f"Unsafe path in archive: {name}")

    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            if sum(i.file_size for i in bundle.infolist()) > MAX_ARCHIVE_BYTES:
                raise ValueError("Archive is too large")
            for info in bundle.infolist():
                validate(info.filename)
            bundle.extractall(destination)
    else:
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            if sum(m.size for m in members) > MAX_ARCHIVE_BYTES:
                raise ValueError("Archive is too large")
            for member in members:
                validate(member.name)
            bundle.extractall(destination, filter="data")


def download(model_id: str, progress=None) -> dict:
    entry = catalog().get(model_id)
    if entry is None:
        raise KeyError(f"{model_id} is not in the catalog")
    try:
        return get(model_id)  # never download the same model twice
    except ModelNotInstalled:
        pass
    if config.is_offline():
        raise RuntimeError(
            f"Offline mode is active (SHADOW_OFFLINE=1); refusing external model download for {model_id!r}. "
            "Install or import the model locally before running offline."
        )
    revision = entry.get("revision", "1")
    directory = config.MODELS / model_id / revision[:12]
    directory.mkdir(parents=True, exist_ok=True)
    source = entry["source"]
    if source == "huggingface":
        from huggingface_hub import HfApi, snapshot_download

        snapshot_download(entry["repo"], revision=entry.get("revision"), local_dir=directory,
                          allow_patterns=entry.get("files"), max_workers=2)
        shutil.rmtree(directory / ".cache", ignore_errors=True)
        info = HfApi().model_info(entry["repo"], revision=entry.get("revision"), files_metadata=True)
        for sibling in info.siblings:
            local = directory / sibling.rfilename
            if sibling.lfs and local.is_file() and _sha256(local) != sibling.lfs.sha256:
                local.unlink()
                raise RuntimeError(f"Checksum mismatch for {sibling.rfilename}; deleted, download again")
    elif source == "url":
        for item in entry["files"]:
            target = directory / item["name"]
            if not target.exists():
                _fetch_url(item["url"], target, progress)
            if item.get("sha256") and _sha256(target) != item["sha256"]:
                target.unlink()
                raise RuntimeError(f"Checksum mismatch for {item['name']}; deleted, download again")
            if item.get("extract"):
                safe_extract(target, directory)
                target.unlink()
    else:
        raise ValueError(f"Unknown model source {source!r}")
    return _register(model_id, revision[:12], directory, entry)


def register_local(model_id: str, source: Path, meta: dict) -> dict:
    """Register a folder produced by training or optimization, or supplied by the user."""
    if not source.is_dir():
        raise ValueError(f"Not a folder: {source}")
    if not model_id.replace("-", "").replace("_", "").replace(".", "").isalnum() or model_id.startswith("."):
        raise ValueError("Model ids may contain letters, digits, '-', '_' and '.'")
    revision = time.strftime("%Y%m%d%H%M%S")
    directory = config.MODELS / model_id / revision
    shutil.copytree(source, directory, ignore=shutil.ignore_patterns(MANIFEST, ".cache"))
    return _register(model_id, revision, directory, {"license": "unknown", **meta})


def verify(model_id: str) -> dict:
    directory = path_of(model_id)
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    bad = [name for name, entry in manifest.items()
           if not (directory / name).is_file() or _sha256(directory / name) != entry["sha256"]]
    return {"id": model_id, "ok": not bad, "files": len(manifest), "bad": bad}


def preflight_models(model_ids: list[str], *, strict: bool = False) -> dict:
    """Check that every requested model is installed locally with its expected directory and files."""
    seen: list[str] = []
    for model_id in model_ids:
        if model_id and model_id not in seen:
            seen.append(model_id)
    missing: list[str] = []
    for model_id in seen:
        try:
            model = get(model_id)
        except ModelNotInstalled:
            missing.append(model_id)
            continue
        directory = Path(model["directory"])
        if not directory.is_dir():
            missing.append(model_id)
            continue
        manifest_path = directory / MANIFEST
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                missing.append(model_id)
                continue
            if not manifest or any(not (directory / name).is_file() for name in manifest):
                missing.append(model_id)
                continue
        elif not _files(directory):
            missing.append(model_id)
            continue
        model_files = model["meta"].get("model_files") or {}
        if isinstance(model_files, dict) and any(not isinstance(rel, str) or not (directory / rel).is_file() for rel in model_files.values()):
            missing.append(model_id)
    offline = config.is_offline()
    result = {"ok": not missing, "missing": missing, "offline": offline}
    if strict and missing:
        joined = ", ".join(missing)
        if offline:
            raise RuntimeError(
                f"Offline mode is active (SHADOW_OFFLINE=1) and required models are missing locally: {joined}. "
                "Import or install them locally before running offline."
            )
        raise RuntimeError(
            f"Required models are not installed locally: {joined}. "
            "Run: shadow models download <model_id>"
        )
    return result


def rollback(model_id: str) -> dict:
    """Activate the revision installed before the current one."""
    current = get(model_id)
    with db.session() as connection:
        row = connection.execute(
            "SELECT revision FROM models WHERE id=? AND added_at<? ORDER BY added_at DESC LIMIT 1",
            (model_id, current["added_at"])).fetchone()
        if row is None:
            raise ValueError(f"{model_id} has no earlier revision")
        connection.execute("UPDATE models SET active=(revision=?) WHERE id=?", (row["revision"], model_id))
    return get(model_id)


def delete(model_id: str) -> None:
    with db.session() as connection:
        rows = connection.execute("SELECT path FROM models WHERE id=?", (model_id,)).fetchall()
        if not rows:
            raise ModelNotInstalled(model_id)
        connection.execute("DELETE FROM models WHERE id=?", (model_id,))
    for row in rows:
        shutil.rmtree(config.safe_path(config.MODELS / row["path"], roots=(config.MODELS,)), ignore_errors=True)


def approve(model_id: str, report_path: Path) -> dict:
    """Approval requires a quality report that was evaluated by a person and passed."""
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("model_id") != model_id or not report.get("passed") or not report.get("human_reviewed"):
        raise ValueError("Approval needs a passing, human-reviewed quality report for this exact model")
    model = get(model_id)
    with db.session() as connection:
        connection.execute("UPDATE models SET approval='approved', approval_report=? WHERE id=? AND revision=?",
                           (str(report_path), model_id, model["revision"]))
    return get(model_id)


def revoke(model_id: str, report_path: Path) -> None:
    with db.session() as connection:
        connection.execute("UPDATE models SET approval='unapproved', approval_report=NULL "
                           "WHERE id=? AND approval_report=?", (model_id, str(report_path)))


def export(model_id: str) -> Path:
    model = get(model_id)
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    target = config.unique_path(config.OUTPUTS / f"{model_id}-{model['revision']}.zip")
    directory = Path(model["directory"])
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as bundle:
        for path in _files(directory):
            bundle.write(path, path.relative_to(directory).as_posix())
        bundle.writestr("shadow_model.json", json.dumps({"id": model_id, "meta": model["meta"]}))
    return target


def import_archive(archive: Path) -> dict:
    staging = config.DATA / "tmp" / f"import-{int(time.time() * 1000)}"
    try:
        safe_extract(archive, staging)
        info = json.loads((staging / "shadow_model.json").read_text(encoding="utf-8"))
        (staging / "shadow_model.json").unlink()
        return register_local(info["id"], staging, info["meta"])
    finally:
        shutil.rmtree(staging, ignore_errors=True)


@jobs.handler("model_download")
def _download_job(context: jobs.JobContext, params: dict) -> dict:
    model_id = params["model_id"]
    context.progress(0.01, "download", f"Downloading {model_id}")
    model = download(model_id, lambda fraction: context.progress(fraction * 0.95, "download", model_id))
    context.log(f"Installed {model_id} ({model['size_bytes'] / 1e6:.1f} MB)")
    return {"model_id": model_id, "size_bytes": model["size_bytes"], "revision": model["revision"]}
