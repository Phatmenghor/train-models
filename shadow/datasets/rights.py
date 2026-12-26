"""Version-bound, explicit human declarations. No license inference from corpus names."""
import hashlib
import json
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from shadow import db
from shadow.datasets import versions
from shadow.datasets.policy import evaluation_only


class Attestation(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    reviewer: str = Field(min_length=1, max_length=128)
    evidence: str = Field(min_length=5, max_length=2000)
    commercial_training: StrictBool
    dialogue_zh_km: StrictBool = False
    khmer_voice_consent: StrictBool = False


db.ensure_schema("""
CREATE TABLE IF NOT EXISTS dataset_reviews (
  name TEXT NOT NULL, version TEXT NOT NULL, digest TEXT NOT NULL, reviewed REAL NOT NULL,
  declaration TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dataset_review_lookup ON dataset_reviews(name, version, reviewed);
""")


def digest(folder: Path):
    return hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()


def record(name, version, declaration):
    folder = versions.version_dir(name, version)
    key = digest(folder)
    meta = versions.manifest(name, version)
    if declaration.commercial_training:
        if not meta["counts"]["train"] or evaluation_only(name):
            raise ValueError("A separate training split is required. Evaluation sets cannot be approved.")
        if not meta.get("require_review"):
            raise ValueError("Create a reviewed-only version after approving or correcting the records.")
        if meta["kind"] == "translation" and not declaration.dialogue_zh_km:
            raise ValueError("Confirm the Mandarin–Khmer dialogue domain.")
        if meta["kind"] == "voice" and not declaration.khmer_voice_consent:
            raise ValueError("Document consent for each Khmer voice before declaring rights.")
        if meta["kind"] not in ("translation", "voice"):
            raise ValueError("This review covers translation or voice training only.")
        if not versions.verify(name, version)["ok"]:
            raise ValueError("Files changed after versioning. Create a new reviewed split.")
        for license_name in meta["licenses"]:
            if any(term in license_name.casefold() for term in ("-nc", "research-only", "unspecified", "unknown", "test-only", "noncommercial", "non-commercial")):
                raise ValueError(f"Resolve the license restriction first: {license_name}")
    with db.session() as conn:
        conn.execute("INSERT INTO dataset_reviews VALUES(?,?,?,?,?)",
                     (name, version, key, time.time(), declaration.model_dump_json()))
    return summary(name)


def summary(name):
    # Read only the current version's small manifest during polling.
    from shadow.datasets import store
    latest = max((p for p in store.directory(name).glob("v*") if p.name[1:].isdigit()
                  and (p/"manifest.json").is_file()), key=lambda p: int(p.name[1:]), default=None)
    if not latest:
        return {"train_rows": 0, "commercial_use": None, "evaluation_only": evaluation_only(name)}
    meta = versions.manifest(name, latest.name)
    with db.session() as conn:
        row = conn.execute("SELECT declaration, reviewed FROM dataset_reviews WHERE name=? AND version=? "
                           "AND digest=? ORDER BY reviewed DESC, rowid DESC LIMIT 1",
                           (name, latest.name, digest(latest))).fetchone()
    review = json.loads(row["declaration"]) if row else {}
    approved = review.get("commercial_training")
    return dict(current_version=latest.name, train_rows=meta["counts"]["train"], splits=meta["counts"],
                licenses=meta["licenses"], evaluation_only=evaluation_only(name),
                commercial_use=approved, training_allowed=approved, validated=bool(approved),
                language_pair="zh-km" if review.get("dialogue_zh_km") else None,
                language="km" if review.get("khmer_voice_consent") else None,
                consent=review.get("khmer_voice_consent"), reviewer=review.get("reviewer"),
                verified_at=row["reviewed"] if row else None)
