"""HTTP routes for reading evaluation reports, entering human ratings and approving a model."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from shadow import config, registry
from shadow.evaluation import report, sheets

router = APIRouter(prefix="/evaluation")


class Ratings(BaseModel):
    reviewer: str
    scores: dict[str, float]
    comment: str = ""


@router.get("/criteria")
def criteria():
    return {"weights": report.WEIGHTS, "scopes": report.SCOPES, "pass_mark": report.PASS_MARK}


@router.get("/reports")
def get_reports(model_id: str | None = None):
    return report.list_reports(model_id)


@router.get("/reports/{report_id}")
def get_report(report_id: str):
    return report.get(report_id)


@router.post("/reports/{report_id}/ratings")
def add_ratings(report_id: str, ratings: Ratings):
    return report.rate(report_id, ratings.reviewer, ratings.scores, ratings.comment)


class SheetRequest(BaseModel):
    limit: int = 50
    seed: int = 13
    show_reference: bool = False


class SheetUpload(BaseModel):
    reviewer: str
    path: str


@router.post("/reports/{report_id}/sheet")
def export_sheet(report_id: str, request: SheetRequest):
    path = sheets.export(report_id, **request.model_dump())
    return {"path": path.relative_to(config.DATA).as_posix()}


@router.post("/reports/{report_id}/sheet/ratings")
def import_sheet(report_id: str, upload: SheetUpload):
    return sheets.import_ratings(report_id, upload.reviewer, config.safe_path(upload.path))


@router.post("/reports/{report_id}/approve")
def approve(report_id: str):
    """The registry refuses unless the report passed and was fully reviewed by people."""
    found = report.get(report_id)
    installed = registry.get(found["model_id"])
    if found["model_revision"] != installed["revision"]:
        raise ValueError("The report was made for a different revision of this model")
    model = registry.approve(found["model_id"], report.directory() / f"{report_id}.json")
    return {"model_id": model["id"], "approval": model["approval"]}
