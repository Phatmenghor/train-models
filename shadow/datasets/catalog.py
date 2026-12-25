"""Catalog of external data sources (sources.yaml) with resumable, checksummed downloads."""
from __future__ import annotations

from pathlib import Path

import yaml

from shadow import config, registry
from shadow.datasets import validate

SOURCES = Path(__file__).with_name("sources.yaml")


def sources() -> dict[str, dict]:
    with SOURCES.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["sources"]


def download(source_id: str, progress=lambda fraction, name: None) -> dict:
    entry = sources().get(source_id)
    if entry is None:
        raise KeyError(f"{source_id} is not in the dataset catalog")
    if not entry.get("files"):
        raise ValueError(f"{source_id} has no direct download; see {entry['url']}. {entry.get('notes', '')}")
    directory = config.INPUTS / "sources" / source_id
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for index, item in enumerate(entry["files"]):
        target = directory / item["name"]
        if not target.exists():
            registry._fetch_url(item["url"], target,
                                lambda f: progress((index + f) / len(entry["files"]), item["name"]))
        digest = validate.file_sha(target)
        if item.get("sha256") and digest != item["sha256"]:
            target.unlink()
            raise RuntimeError(f"Checksum mismatch for {item['name']}; deleted, download again")
        files.append({"path": target.relative_to(config.DATA).as_posix(), "sha256": digest,
                      "checksum_pinned": bool(item.get("sha256")), "size_bytes": target.stat().st_size})
    return {"source_id": source_id, "license": entry["license"], "license_verified": entry["license_verified"],
            "files": files}
