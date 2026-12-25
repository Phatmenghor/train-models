"""Routes under /optimize."""
from __future__ import annotations

import json

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from shadow import config, jobs
from shadow.optimize import core

router = APIRouter(prefix="/optimize")


class OptimizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    operation: str
    dataset: str | None = None
    split: str = "test"
    samples: int = Field(100, ge=1, le=5000)
    max_chrf_drop: float = Field(2.0, ge=0)
    min_chrf: float | None = None
    register_as: str | None = None
    accept_unverified: bool = False


@router.get("/operations")
def operations():
    return {"operations": list(core.OPERATIONS), "unsupported": core.UNSUPPORTED}


@router.post("/jobs", status_code=201)
def create(request: OptimizeRequest):
    if request.operation in core.UNSUPPORTED or request.operation not in core.OPERATIONS:
        raise ValueError(core.UNSUPPORTED.get(request.operation, f"Unknown operation {request.operation!r}"))
    return jobs.create("optimize", request.model_dump())


@router.get("/reports")
def reports():
    if not config.REPORTS.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(config.REPORTS.glob("optimize-*.json"))]
