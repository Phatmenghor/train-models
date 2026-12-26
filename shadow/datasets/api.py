"""HTTP routes for browsing, reviewing, versioning and exporting datasets. Long work goes through /jobs."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from shadow import config
from shadow.datasets import catalog, store, versions, rights

router = APIRouter(prefix="/datasets")


class Review(BaseModel):
    reviewer: str
    status: str | None = None
    zh: str | None = None
    km: str | None = None
    speaker: str | None = None


class VersionRequest(BaseModel):
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 13
    require_review: bool = False
    include_near_duplicates: bool = True
    holdout: list[str] = []


@router.get("")
def get_datasets():
    return [{**item, **rights.summary(item["name"])} for item in store.list_datasets()]


@router.post("/{name}/versions/{version}/rights")
def review_rights(name: str, version: str, declaration: rights.Attestation):
    return rights.record(name, version, declaration)


@router.get("/sources")
def get_sources():
    return [{"id": key, **value} for key, value in catalog.sources().items()]


@router.patch("/records/{record_id}")
def review_record(record_id: int, review: Review):
    return store.review(record_id, **review.model_dump())


@router.get("/{name}/records")
def get_records(name: str, q: str = "", status: str = "", source: str = "", speaker: str = "", issue: str = "",
                max_score: float | None = None, limit: int = 50, offset: int = 0):
    return store.search(name, q, status, source, speaker, issue, max_score, limit, offset)


@router.get("/{name}/stats")
def get_stats(name: str):
    return store.stats(name)


@router.get("/{name}/versions")
def get_versions(name: str):
    return versions.list_versions(name)


@router.post("/{name}/versions", status_code=201)
def make_version(name: str, request: VersionRequest):
    return versions.create_version(name, **request.model_dump())


@router.get("/{name}/versions/{version}/verify")
def verify_version(name: str, version: str):
    return versions.verify(name, version)


@router.post("/{name}/versions/{version}/export")
def export_version(name: str, version: str, format: str = "zip"):
    return {"path": versions.export(name, version, format).relative_to(config.DATA).as_posix()}
