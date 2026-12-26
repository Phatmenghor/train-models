"""Immutable, checksummed dataset versions with a leak-free train/validation/test split, and export."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

from shadow import config
from shadow.datasets import store, validate
from shadow.datasets.policy import check_training_source

SPLITS = ("train", "validation", "test")


def split_groups(items: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 13) -> dict[str, list[dict]]:
    """Assign whole groups to splits. Records sharing a source or a speaker are one group."""
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        while parent.setdefault(key, key) != key:
            parent[key] = key = parent[parent[key]]
        return key

    for item in items:
        if item.get("speaker") and item.get("audio"):
            parent[find("speaker:" + item["speaker"])] = find("source:" + item["source"])
    by_id = {item["id"]: item for item in items if "id" in item}
    for item in items:  # near-identical lines must not end up on both sides of a split
        for issue in item.get("issues", ()):
            if issue.startswith("near_duplicate:") and (other := by_id.get(int(issue.split(":")[1]))):
                parent[find("source:" + item["source"])] = find("source:" + other["source"])
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(find("source:" + item["source"]), []).append(item)

    order = sorted(groups.items(),
                   key=lambda g: (-len(g[1]), hashlib.sha256(f"{seed}:{g[1][0]['source']}".encode()).hexdigest()))
    chosen: list[list[list[dict]]] = [[], [], []]
    for _, group in order:
        deficit = [ratios[i] * len(items) - sum(map(len, chosen[i])) for i in range(3)]
        chosen[deficit.index(max(deficit))].append(group)
    for target in (1, 2):  # with few groups, still hold one out when train can spare it
        if ratios[target] and not chosen[target] and len(chosen[0]) > 1:
            chosen[target].append(chosen[0].pop())
    return {name: [i for group in chosen[n] for i in group] for n, name in enumerate(SPLITS)}


def _public(item: dict, kind: str) -> dict:
    if kind != "translation":
        return {"audio": item["audio"], "text": item["km"], "speaker": item["speaker"],
                "consent": item["consent"], "license": item["license"], "source": item["source"]}
    record = {"zh": item["zh"], "km": item["km"], "source": item["source"], "license": item["license"]}
    if item["context"]:
        record["context"] = item["context"]
    if item["speaker"]:
        record["speaker"] = item["speaker"]
    return record


def _keys(item: dict) -> list[str]:
    """What identifies a line across datasets: each language's text without spacing and punctuation."""
    return [f"{field}:{text}" for field in ("zh", "km") if (text := validate._strip(item.get(field) or ""))]


def _held_lines(holdout: list[str]) -> set[str]:
    held: set[str] = set()
    for reference in holdout:
        name, _, version = reference.partition("/")
        folder = version_dir(name, version)
        for split in SPLITS:
            with (folder / f"{split}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    held.update(_keys({"zh": row.get("zh"), "km": row.get("km", row.get("text"))}))
    return held


def create_version(name: str, ratios=(0.8, 0.1, 0.1), seed: int = 13, require_review: bool = False,
                   include_near_duplicates: bool = True, holdout: list[str] | None = None) -> dict:
    """`holdout`: "<name>/<version>" test sets whose lines (either language) must not enter this version."""
    kind = store.get(name)["kind"]
    if len(ratios) != 3 or min(ratios) < 0 or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("ratios must be three non-negative numbers adding up to 1")
    wanted = ("approved", "corrected") if require_review else ("approved", "corrected", "new")
    included, excluded = [], {"status": 0, "duplicate": 0, "errors": 0}
    held = _held_lines(holdout or [])
    if holdout:
        excluded["holdout"] = 0
    rejected: set[int] = set()
    for item in store.iter_records(name):
        if item["score"] is None:
            raise RuntimeError("Some records are not validated yet; run dataset_validate first")
        if item["status"] == "rejected":
            rejected.add(item["id"])
        if item["status"] not in wanted:
            excluded["status"] += 1
        elif held and any(k in held for k in _keys(item)):
            excluded["holdout"] += 1
        # The copy of a line that a reviewer has since rejected is no longer a duplicate.
        elif (item["dup_of"] and item["dup_of"] not in rejected) or (not include_near_duplicates
                                and any(i.startswith("near_duplicate") for i in item["issues"])):
            excluded["duplicate"] += 1
        elif validate.blocking(item):
            excluded["errors"] += 1
        else:
            included.append(item)
    if not included:
        raise ValueError(f"No usable records (excluded: {excluded})")
    if ratios[0] or ratios[1]:
        check_training_source(name)
        for row in included:
            check_training_source(row["source"])
    splits = split_groups(included, tuple(ratios), seed)

    root = store.directory(name)
    numbers = [int(p.name[1:]) for p in root.glob("v*") if p.name[1:].isdigit()]
    version = f"v{max(numbers, default=0) + 1}"
    staging = root / f".{version}-{time.time_ns()}"
    staging.mkdir(parents=True)
    try:
        for split, items in splits.items():
            with (staging / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for item in items:
                    handle.write(json.dumps(_public(item, kind), ensure_ascii=False) + "\n")
        if kind != "translation":
            (staging / "audio").mkdir()
            for audio in {i["audio"] for i in included}:
                shutil.copy2(root / audio, staging / audio)
        files = {p.relative_to(staging).as_posix(): validate.file_sha(p)
                 for p in sorted(staging.rglob("*")) if p.is_file()}
        warnings = [f"{split} is empty: too few separate sources/speakers" for split, n in zip(SPLITS, ratios)
                    if n and not splits[split]]
        manifest = {"dataset": name, "version": version, "kind": kind, "created_at": time.time(), "seed": seed,
                    "ratios": list(ratios), "require_review": require_review, "holdout": holdout or [],
                    "counts": {s: len(v) for s, v in splits.items()},
                    "sources": {s: sorted({i["source"] for i in v}) for s, v in splits.items()},
                    "licenses": sorted({i["license"] for i in included}), "excluded": excluded,
                    "warnings": warnings, "files": files}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(root / version)  # fails rather than replacing an existing version
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return manifest


def version_dir(name: str, version: str) -> Path:
    root = store.directory(name)
    target = config.safe_path(root / version, roots=(root,))
    if not (target / "manifest.json").is_file():
        raise KeyError(f"No version {version} of dataset {name}")
    return target


def manifest(name: str, version: str) -> dict:
    return json.loads((version_dir(name, version) / "manifest.json").read_text(encoding="utf-8"))


def list_versions(name: str) -> list[dict]:
    store.get(name)
    found = [p.name for p in store.directory(name).glob("v*") if (p / "manifest.json").is_file()]
    return [manifest(name, v) for v in sorted(found, key=lambda v: int(v[1:]))]


def verify(name: str, version: str) -> dict:
    target = version_dir(name, version)
    bad = [f for f, sha in manifest(name, version)["files"].items()
           if not (target / f).is_file() or validate.file_sha(target / f) != sha]
    return {"dataset": name, "version": version, "ok": not bad, "bad": bad}


def export(name: str, version: str, fmt: str = "zip") -> Path:
    """zip: the whole version folder. jsonl/csv/tsv: all splits in one file with a `split` column."""
    if fmt not in ("zip", "jsonl", "csv", "tsv"):
        raise ValueError("format must be zip, jsonl, csv or tsv")
    if not verify(name, version)["ok"]:
        raise RuntimeError("Version files do not match their checksums; refusing to export")
    source = version_dir(name, version)
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    target = config.unique_path(config.OUTPUTS / f"{name}-{version}.{fmt}")
    if fmt == "zip":
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(source).as_posix())
        return target
    items = []
    for split in SPLITS:
        with (source / f"{split}.jsonl").open(encoding="utf-8") as handle:
            items += [{"split": split, **json.loads(line)} for line in handle]
    with target.open("w", encoding="utf-8", newline="") as handle:
        if fmt == "jsonl":
            handle.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
        else:
            columns = list(dict.fromkeys(k for i in items for k in i))
            writer = csv.DictWriter(handle, columns, delimiter="\t" if fmt == "tsv" else ",")
            writer.writeheader()
            writer.writerows(items)
    return target
