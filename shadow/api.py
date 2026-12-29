"""Internal HTTP service used by the desktop app. Bound to localhost by Compose; no public surface."""
from __future__ import annotations

import hmac
import importlib
import logging
import os
import re
import shutil
import time

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from shadow import config, hardware, jobs, registry

log = logging.getLogger("shadow.api")
MAX_UPLOAD = int(os.environ.get("SHADOW_MAX_UPLOAD_GB", "20")) * 2**30
ROUTER_MODULES = ("shadow.pipeline_api", "shadow.gemini_api", "shadow.datasets.api", "shadow.training.api",
                  "shadow.optimize.api", "shadow.evaluation.api")

config.ensure_dirs()
app = FastAPI(title="Shadow AI Studio", docs_url="/docs", redoc_url=None)


@app.middleware("http")
async def require_token(request: Request, call_next):
    token = os.environ.get("SHADOW_API_TOKEN")
    if token and request.url.path != "/health":
        if not hmac.compare_digest(request.headers.get("x-shadow-token", "").encode(), token.encode()):
            return JSONResponse({"detail": "Missing or wrong API token"}, status_code=401)
    # A web page in the user's browser must not be able to drive the local service.
    host = request.headers.get("host", "").rsplit(":", 1)[0]
    allowed = os.environ.get("SHADOW_ALLOWED_HOSTS", "localhost,127.0.0.1,api,testserver").split(",")
    if host not in allowed or request.headers.get("origin"):
        return JSONResponse({"detail": "Request refused"}, status_code=403)
    return await call_next(request)


@app.exception_handler(KeyError)
async def not_found(_: Request, error: KeyError):
    return JSONResponse({"detail": str(error).strip("'\"")}, status_code=404)


@app.exception_handler(ValueError)
async def bad_request(_: Request, error: ValueError):
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.exception_handler(RuntimeError)
async def conflict(_: Request, error: RuntimeError):
    return JSONResponse({"detail": str(error)}, status_code=409)


@app.get("/health")
def health():
    jobs.list_jobs(limit=1)
    return {
        "status": "ok",
        "worker_alive": jobs.worker_alive(),
        "offline": config.is_offline(),
        "offline_inference": config.is_offline_inference(),
    }


@app.get("/hardware")
def get_hardware():
    info = hardware.from_worker("hardware") or hardware.detect()
    # The worker reports its hardware once, at start-up; free space changes, so read it now.
    info = {**info, "disk_free_gb": round(shutil.disk_usage(config.DATA).free / 2**30, 1)}
    return {"hardware": info, "recommended": hardware.recommend(info),
            "profiles": {name: profile.to_dict() for name, profile in config.PROFILES.items()},
            "storage": hardware.recent_storage(int(time.monotonic() // 60))}


@app.get("/usage")
def get_usage():
    data = dict(hardware.from_worker("usage") or hardware.usage())
    data.setdefault("storage", hardware.storage_usage())
    # The dashboard refreshes this endpoint; /hardware is read once, when the window opens.
    data["disk_free_gb"] = round(shutil.disk_usage(config.DATA).free / 2**30, 1)
    return data


class JobRequest(BaseModel):
    type: str
    params: dict = Field(default_factory=dict)
    priority: int = Field(5, ge=1, le=9)


@app.post("/jobs", status_code=201)
def create_job(request: JobRequest):
    handlers = jobs.load_handlers()
    if request.type not in handlers:
        raise ValueError(f"Unknown job type {request.type!r}. Known: {sorted(handlers)}")
    return jobs.create(request.type, request.params, request.priority)


@app.post("/queue/order")
def order_queue(body: dict):
    jobs.set_order([str(i) for i in body.get("ids", [])])
    return {"ok": True}


@app.get("/jobs")
def get_jobs(status: str | None = None, type: str | None = None, search: str | None = None,
             limit: int = 50, offset: int = 0):
    return jobs.list_jobs(status, type, search, min(limit, 500), max(offset, 0))


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    return jobs.get(job_id)


@app.get("/jobs/{job_id}/logs")
def get_logs(job_id: str, level: str | None = None, search: str | None = None, limit: int = 500):
    return jobs.logs(job_id, level, search, min(limit, 5000))


@app.post("/jobs/{job_id}/{action}")
def job_action(job_id: str, action: str, params: dict | None = None):
    def resume(identifier):
        # A resume may switch how the rest is translated; nothing else about a job changes.
        wanted = {k: v for k, v in (params or {}).items() if k.startswith("translate_")}
        if wanted:
            jobs.set_params(identifier, wanted)
        return jobs.resume(identifier)

    actions = {"cancel": jobs.cancel, "pause": jobs.pause, "resume": resume,
               "retry": lambda i: jobs.retry(i, params)}
    if action not in actions:
        raise KeyError(f"Unknown action {action}")
    return actions[action](job_id)


@app.get("/models")
def get_models():
    return registry.overview()


@app.post("/models/{model_id}/verify")
def verify_model(model_id: str):
    return registry.verify(model_id)


@app.post("/models/{model_id}/rollback")
def rollback_model(model_id: str):
    return registry.rollback(model_id)


@app.post("/models/{model_id}/export")
def export_model(model_id: str):
    return {"path": registry.export(model_id).relative_to(config.DATA).as_posix()}


@app.delete("/models/{model_id}")
def delete_model(model_id: str):
    registry.delete(model_id)
    return {"deleted": model_id}


@app.post("/uploads", status_code=201)
def upload(file: UploadFile):
    name = re.sub(r"[^\w.\- ()\[\]]", "_", os.path.basename(file.filename or "upload")).lstrip(".") or "upload"
    while True:  # "xb" so two uploads of the same name can never write into one file
        target = config.unique_path(config.INPUTS / name)
        try:
            handle = target.open("xb")
            break
        except FileExistsError:
            continue
    written = 0
    with handle:
        while block := file.file.read(1 << 20):
            written += len(block)
            if written > MAX_UPLOAD:
                handle.close()
                target.unlink()
                raise HTTPException(413, "File is larger than the upload limit")
            handle.write(block)
    return {"path": target.relative_to(config.DATA).as_posix(), "size_bytes": written}


@app.get("/files")
def list_files(folder: str = "outputs"):
    base = config.safe_path(folder)
    if not base.is_dir():
        return []
    return [{"path": p.relative_to(config.DATA).as_posix(), "size_bytes": p.stat().st_size,
             "modified": p.stat().st_mtime} for p in sorted(base.rglob("*")) if p.is_file()][:2000]


@app.get("/files/download")
def download_file(path: str):
    target = config.safe_path(path, roots=(config.OUTPUTS, config.REPORTS, config.JOBS, config.INPUTS))
    if not target.is_file():
        raise KeyError(f"No file {path}")
    return FileResponse(target, filename=target.name)


for module_name in ROUTER_MODULES:
    try:
        app.include_router(importlib.import_module(module_name).router)
    except Exception:
        log.exception("API routes from %s are unavailable", module_name)
