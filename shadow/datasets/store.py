"""SQLite storage for working datasets: records, search, statistics and human review.

The `km` column holds the Khmer translation for translation datasets and the transcript (Khmer, or also
Chinese for asr) for audio datasets.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter

from shadow import config, db

# asr: recordings with transcripts for speech recognition tests; unlike voice it needs no speaker or consent.
KINDS = ("translation", "voice", "asr")
STATUSES = ("new", "approved", "corrected", "rejected")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

db.ensure_schema(
    """
    CREATE TABLE IF NOT EXISTS datasets (name TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS dataset_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT, dataset TEXT NOT NULL,
        zh TEXT NOT NULL DEFAULT '', km TEXT NOT NULL DEFAULT '', audio TEXT NOT NULL DEFAULT '',
        speaker TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '', license TEXT NOT NULL DEFAULT '',
        consent TEXT NOT NULL DEFAULT '', context TEXT, original TEXT,
        status TEXT NOT NULL DEFAULT 'new', issues TEXT NOT NULL DEFAULT '[]', score REAL, dup_of INTEGER,
        duration REAL, audio_sha TEXT, reviewer TEXT, updated_at REAL NOT NULL
    );
    CREATE INDEX IF NOT EXISTS dataset_records_ds ON dataset_records(dataset, id);
    CREATE TABLE IF NOT EXISTS dataset_imports (job_id TEXT PRIMARY KEY, done INTEGER NOT NULL);
    """
)


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name or "") or name.endswith("."):
        raise ValueError("Dataset names may contain letters, digits, '-', '_' and '.' (max 64)")
    return name


def directory(name: str):
    return config.DATASETS / check_name(name)


def create(name: str, kind: str = "translation") -> dict:
    check_name(name)
    if kind not in KINDS:
        raise ValueError(f"Unknown dataset kind {kind!r}. Choose one of {KINDS}")
    with db.session() as c:
        c.execute("INSERT OR IGNORE INTO datasets VALUES(?,?,?)", (name, kind, time.time()))
    found = get(name)
    if found["kind"] != kind:
        raise ValueError(f"Dataset {name} is a {found['kind']} dataset")
    return found


def get(name: str) -> dict:
    with db.session() as c:
        row = c.execute("SELECT * FROM datasets WHERE name=?", (name,)).fetchone()
    if row is None:
        raise KeyError(f"No dataset {name}")
    return dict(row)


def list_datasets() -> list[dict]:
    with db.session() as c:
        rows = c.execute(
            "SELECT d.name, d.kind, d.created_at, COUNT(r.id) AS records FROM datasets d "
            "LEFT JOIN dataset_records r ON r.dataset=d.name GROUP BY d.name ORDER BY d.name").fetchall()
    return [dict(row) for row in rows]


def row_to_record(row) -> dict:
    record = dict(row)
    for key in ("issues", "context", "original"):
        record[key] = json.loads(record[key]) if record[key] else ([] if key != "original" else None)
    return record


def record(record_id: int) -> dict:
    with db.session() as c:
        row = c.execute("SELECT * FROM dataset_records WHERE id=?", (record_id,)).fetchone()
    if row is None:
        raise KeyError(f"No record {record_id}")
    return row_to_record(row)


def records(name: str, after: int = 0, limit: int = 500) -> list[dict]:
    with db.session() as c:
        rows = c.execute("SELECT * FROM dataset_records WHERE dataset=? AND id>? ORDER BY id LIMIT ?",
                         (name, after, limit)).fetchall()
    return [row_to_record(row) for row in rows]


def iter_records(name: str):
    after = 0
    while batch := records(name, after):
        yield from batch
        after = batch[-1]["id"]


def update_many(changes: list[tuple[int, dict]]) -> None:
    """Write several records in one transaction. Field names come from code, never from requests."""
    with db.session() as c:
        for record_id, fields in changes:
            fields = {**fields, "updated_at": time.time()}
            for key in ("issues", "original"):
                if key in fields and fields[key] is not None:
                    fields[key] = json.dumps(fields[key], ensure_ascii=False)
            assignments = ",".join(f"{name}=?" for name in fields)
            c.execute(f"UPDATE dataset_records SET {assignments} WHERE id=?", (*fields.values(), record_id))


def update(record_id: int, **fields) -> None:
    update_many([(record_id, fields)])


def search(name: str, q: str = "", status: str = "", source: str = "", speaker: str = "", issue: str = "",
           max_score: float | None = None, limit: int = 50, offset: int = 0) -> dict:
    get(name)
    clauses, values = ["dataset=?"], [name]
    if q:
        clauses.append("(instr(zh, ?) > 0 OR instr(km, ?) > 0)")
        values += [q, q]
    for column, value in (("status", status), ("source", source), ("speaker", speaker)):
        if value:
            clauses.append(f"{column}=?")
            values.append(value)
    if issue:
        clauses.append("instr(issues, ?) > 0")
        values.append(issue)
    if max_score is not None:
        clauses.append("score<=?")
        values.append(max_score)
    where = " AND ".join(clauses)
    with db.session() as c:
        total = c.execute(f"SELECT COUNT(*) FROM dataset_records WHERE {where}", values).fetchone()[0]
        rows = c.execute(f"SELECT * FROM dataset_records WHERE {where} ORDER BY id LIMIT ? OFFSET ?",
                         (*values, max(1, min(limit, 500)), max(0, offset))).fetchall()
    return {"total": total, "items": [row_to_record(row) for row in rows]}


def review(record_id: int, reviewer: str, status: str | None = None, zh: str | None = None,
           km: str | None = None, speaker: str | None = None) -> dict:
    """Apply a human decision or correction, keeping the first original text, then re-validate."""
    from shadow.datasets import validate

    if not reviewer.strip():
        raise ValueError("A reviewer name is required")
    if status and status not in STATUSES:
        raise ValueError(f"Status must be one of {STATUSES}")
    current = record(record_id)
    changes = {k: v for k, v in (("zh", zh), ("km", km), ("speaker", speaker)) if v is not None and v != current[k]}
    if changes and current["original"] is None:
        changes["original"] = {"zh": current["zh"], "km": current["km"]}
    if changes:  # duplicate flags described the old text; the next validation recomputes them
        changes.update(dup_of=None, issues=[i for i in current["issues"] if not i.startswith("near_duplicate")])
    status = status or ("corrected" if changes else None)
    if status:
        changes["status"] = status
    update(record_id, reviewer=reviewer.strip(), **changes)
    validate.revalidate(record_id)
    return record(record_id)


def stats(name: str) -> dict:
    kind = get(name)["kind"]
    status, source, license_, issues = Counter(), Counter(), Counter(), Counter()
    speakers: set[str] = set()
    total = duplicates = scored = 0
    score = duration = 0.0
    for item in iter_records(name):
        total += 1
        status[item["status"]] += 1
        source[item["source"]] += 1
        license_[item["license"]] += 1
        issues.update(i.split(":")[0] for i in item["issues"])
        duplicates += item["dup_of"] is not None
        if item["speaker"]:
            speakers.add(item["speaker"])
        duration += item["duration"] or 0
        if item["score"] is not None:
            score += item["score"]
            scored += 1
    return {"name": name, "kind": kind, "records": total, "exact_duplicates": duplicates,
            "status": dict(status), "sources": dict(source), "licenses": dict(license_), "issues": dict(issues),
            "speakers": len(speakers), "audio_hours": round(duration / 3600, 3),
            "validated": scored, "mean_quality_score": round(score / scored, 1) if scored else None}
