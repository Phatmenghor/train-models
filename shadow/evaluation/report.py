"""Quality reports: automatic metrics, human ratings and what is still missing, kept strictly apart.

A final score exists only when a person has rated every item of the report's scope.
"""
from __future__ import annotations

import json
import re
import time

from shadow import config, db, registry

# The 100-point movie score. Every item is a human judgement.
WEIGHTS = {"translation": 20, "natural_khmer": 20, "voice_naturalness": 15, "pronunciation": 10, "context": 10,
           "emotion": 10, "speaker_consistency": 5, "sync": 5, "background": 5}
# Smaller scopes for judging one component; their score is rescaled to 100.
SCOPES = {"movie": tuple(WEIGHTS), "translation": ("translation", "natural_khmer", "context"),
          "voice": ("voice_naturalness", "pronunciation", "emotion", "speaker_consistency")}
PASS_MARK = 70.0
MAX_BROKEN_LINES = 0.01  # share of missing / non-Khmer / untranslated lines that still allows a pass

db.ensure_schema(
    """
    CREATE TABLE IF NOT EXISTS eval_ratings (
        report_id TEXT NOT NULL, reviewer TEXT NOT NULL, item TEXT NOT NULL, score REAL NOT NULL,
        comment TEXT NOT NULL DEFAULT '', ts REAL NOT NULL, PRIMARY KEY (report_id, reviewer, item)
    );
    """
)


def directory():
    return config.REPORTS / "evaluations"


def _path(report_id: str):
    if not re.fullmatch(r"[\w.-]+", report_id) or report_id.startswith("."):
        raise ValueError("Invalid report id")
    return directory() / f"{report_id}.json"


def get(report_id: str) -> dict:
    path = _path(report_id)
    if not path.is_file():
        raise KeyError(f"No evaluation report {report_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_reports(model_id: str | None = None) -> list[dict]:
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in directory().glob("*.json")]
    return sorted((r for r in reports if not model_id or r["model_id"] == model_id), key=lambda r: r["created_at"])


def _evidence_gaps(report: dict) -> list[str]:
    """What an installed model must show, besides ratings, before it can pass."""
    try:
        component = registry.get(report["model_id"])["component"]
    except registry.ModelNotInstalled:
        return []  # nothing installed, so there is nothing that could be approved
    allowed = {"translate": ("translation", "movie"), "voice": ("voice", "movie")}.get(component, ("movie",))
    if report["scope"] not in allowed:
        return [f"a {component} model needs a report of scope {' or '.join(allowed)}"]
    if component != "translate":
        return []
    translation = report["automatic"].get("translation", {})
    if not translation.get("generated_by_model") or "chrf" not in translation:
        return ["no test-set score from this model's own output (give test_set or dataset)"]
    if translation.get("split") == "train":
        return ["the score was measured on training data"]
    return []


def compose(report: dict) -> dict:
    """Recompute the human section, score and verdict from the stored ratings, then save."""
    with db.session() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT reviewer,item,score,comment,ts FROM eval_ratings WHERE report_id=? ORDER BY ts",
            (report["report_id"],))]
    items, incomplete = {}, []
    for name in SCOPES[report["scope"]]:
        ratings = [{k: r[k] for k in ("reviewer", "score", "comment", "ts")} for r in rows if r["item"] == name]
        mean = round(sum(r["score"] for r in ratings) / len(ratings), 2) if ratings else None
        items[name] = {"max": WEIGHTS[name], "mean": mean, "ratings": ratings}
        if mean is None:
            incomplete.append(name)
    score = None
    if not incomplete:
        score = round(100 * sum(i["mean"] for i in items.values()) / sum(i["max"] for i in items.values()), 1)
    translation = report["automatic"].get("translation", {})
    broken = translation.get("broken_line_share", 0.0)
    blockers = [f"{broken:.1%} of translated lines are missing or not Khmer"] if broken > MAX_BROKEN_LINES else []
    blockers += _evidence_gaps(report)
    report.update(human={"items": items, "reviewers": sorted({r["reviewer"] for r in rows})},
                  incomplete=incomplete, blockers=blockers, final_score=score,
                  human_reviewed=not incomplete,
                  passed=score is not None and score >= report["pass_mark"] and not blockers)
    path = _path(report["report_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)
    if not report["passed"]:  # later ratings can withdraw an approval that rested on this report
        registry.revoke(report["model_id"], path)
    return report


def create(model_id: str, automatic: dict, scope: str = "movie", pass_mark: float = PASS_MARK) -> dict:
    if not model_id or not re.fullmatch(r"[\w.-]+", model_id):
        raise ValueError("A model_id is required (letters, digits, '-', '_', '.')")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {sorted(SCOPES)}")
    if not 0 < float(pass_mark) <= 100:
        raise ValueError("pass_mark must be between 0 and 100")
    try:
        revision = registry.get(model_id)["revision"]
    except registry.ModelNotInstalled:
        revision = None
    stem = f"{model_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    report_id = config.unique_path(directory() / f"{stem}.json").stem.replace(" (", "-").replace(")", "")
    return compose({"report_id": report_id, "model_id": model_id, "model_revision": revision, "scope": scope,
                    "pass_mark": float(pass_mark), "created_at": time.time(), "automatic": automatic})


def rate(report_id: str, reviewer: str, scores: dict[str, float], comment: str = "") -> dict:
    """Store one reviewer's points (0..weight) per item; resubmitting replaces that reviewer's earlier value."""
    report = get(report_id)
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("A reviewer name is required")
    if not scores:
        raise ValueError("No scores given")
    for item, score in scores.items():
        if item not in SCOPES[report["scope"]]:
            raise ValueError(f"{item!r} is not rated in a {report['scope']} report")
        if not 0 <= score <= WEIGHTS[item]:
            raise ValueError(f"{item} must be between 0 and {WEIGHTS[item]}")
    with db.session() as c:
        for item, score in scores.items():
            c.execute("INSERT OR REPLACE INTO eval_ratings VALUES(?,?,?,?,?,?)",
                      (report_id, reviewer, item, float(score), comment, time.time()))
    return compose(report)
