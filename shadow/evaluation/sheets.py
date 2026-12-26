"""Rating sheets for a native Khmer reviewer: export a report's lines to CSV, import the filled scores.

Each line is scored on the items that can be judged per line; speaker consistency and background sound are
judged once, in the row whose item is "overall". A reviewer's score for an item is the mean of their line
scores and is counted only when every exported line has one, so a few rated lines never stand for all.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

from shadow import config, db
from shadow.evaluation import report

OVERALL = "overall"
WHOLE_FILE = ("speaker_consistency", "background")
# Items that need sound; left out of the sheet when the report has no audio at all.
NEEDS_AUDIO = ("voice_naturalness", "pronunciation", "emotion", "sync", "speaker_consistency", "background")
INFO = ("item", "zh", "khmer", "reference", "speaker", "start", "end", "audio", "media")

db.ensure_schema(
    """
    CREATE TABLE IF NOT EXISTS eval_line_ratings (
        report_id TEXT NOT NULL, reviewer TEXT NOT NULL, line TEXT NOT NULL, item TEXT NOT NULL,
        score REAL NOT NULL, comment TEXT NOT NULL DEFAULT '', ts REAL NOT NULL,
        PRIMARY KEY (report_id, reviewer, line, item)
    );
    """
)


def _items_path(report_id: str) -> Path:
    report._path(report_id)  # validates the id
    return report.directory() / "items" / f"{report_id}.jsonl"


def save_items(report_id: str, lines: list[dict]) -> None:
    path = _items_path(report_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"item": str(n), **line}, ensure_ascii=False) + "\n"
                            for n, line in enumerate(lines, 1)), encoding="utf-8")


def items(report_id: str) -> list[dict]:
    path = _items_path(report_id)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def _safe_cell(value) -> str:
    """Stop spreadsheet programs from running text as a formula."""
    text = str(value)
    return f"'{text}" if text[:1] in "=+-@" else text


def export(report_id: str, limit: int = 50, seed: int = 13, show_reference: bool = False) -> Path:
    """Write the sheet to data/outputs. A long report is sampled (same seed, same lines). The reference
    translation is hidden unless asked for, so it does not steer the judgement."""
    found = report.get(report_id)
    lines = items(report_id)
    if not lines:
        raise ValueError("This report has no lines or audio to rate; rate it as a whole instead")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if len(lines) > limit:
        lines = [lines[i] for i in sorted(random.Random(seed).sample(range(len(lines)), limit))]
    has_audio = any(line.get("audio") or line.get("media") for line in lines)
    scope = [n for n in report.SCOPES[found["scope"]] if has_audio or n not in NEEDS_AUDIO]
    header = [f"{n} (0-{report.WEIGHTS[n]})" for n in scope]
    columns = [c for c in INFO if c != "reference" or show_reference]
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    target = config.unique_path(config.OUTPUTS / f"ratings-{report_id}.csv")
    with target.open("w", encoding="utf-8-sig", newline="") as handle:  # the BOM lets Excel show Khmer
        writer = csv.writer(handle)
        writer.writerow([*columns, *header, "comment"])
        for line in lines:
            values = {**line, "khmer": line.get("km", "")}
            writer.writerow([_safe_cell(values.get(c, "")) for c in columns])
        if any(n in WHOLE_FILE for n in scope):
            writer.writerow([OVERALL])
    return target


def import_ratings(report_id: str, reviewer: str, path: Path) -> dict:
    """Read a filled sheet. Returns the updated report plus which items were accepted or incomplete."""
    found = report.get(report_id)
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("A reviewer name is required")
    scope = report.SCOPES[found["scope"]]
    known = {line["item"] for line in items(report_id)} | {OVERALL}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.readline()
        handle.seek(0)
        # Excel in some locales saves "CSV" with semicolons or tabs.
        delimiter = max(",;\t", key=sample.count)
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    columns = {name.split(" (")[0]: name for name in (rows[0] if rows else {}) if name and name.split(" (")[0] in scope}
    if not columns or "item" not in rows[0]:
        raise ValueError("This is not a rating sheet of this report")
    scores: dict[str, list[tuple[str, float, str]]] = {}
    expected: dict[str, int] = {}
    seen: set[str] = set()
    for row in rows:
        line = (row["item"] or "").strip()
        if not line:
            continue
        if line not in known or line in seen:
            raise ValueError(f"Unknown or repeated item {line!r} in the sheet")
        seen.add(line)
        for name, column in columns.items():
            if (line == OVERALL) != (name in WHOLE_FILE):
                continue
            expected[name] = expected.get(name, 0) + 1
            raw = (row[column] or "").strip()
            if not raw:
                continue
            try:
                score = float(raw)
            except ValueError:
                raise ValueError(f"Item {line}: {name} is not a number: {raw!r}") from None
            if not 0 <= score <= report.WEIGHTS[name]:
                raise ValueError(f"Item {line}: {name} must be between 0 and {report.WEIGHTS[name]}")
            scores.setdefault(name, []).append((line, score, (row.get("comment") or "").strip()))
    if not scores:
        raise ValueError("The sheet has no scores")
    complete = {name: round(sum(s for _, s, _ in values) / len(values), 2)
                for name, values in scores.items() if len(values) == expected[name]}
    with db.session() as c:  # a resubmitted sheet replaces this reviewer's earlier lines
        c.execute("DELETE FROM eval_line_ratings WHERE report_id=? AND reviewer=?", (report_id, reviewer))
        for name, values in scores.items():
            c.executemany("INSERT INTO eval_line_ratings VALUES(?,?,?,?,?,?,?)",
                          [(report_id, reviewer, line, name, score, comment, time.time())
                           for line, score, comment in values])
    lines_rated = len({line for values in scores.values() for line, _, _ in values} - {OVERALL})
    result = report.rate(report_id, reviewer, complete, f"rating sheet, {lines_rated} lines") if complete else found
    return {"report": result, "accepted": complete,
            "partly_rated": {n: f"{len(v)}/{expected[n]}" for n, v in scores.items() if n not in complete}}
