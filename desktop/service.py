"""All-in-one mode: the desktop calls the service routes inside its own process. No server, port or Docker.

The route table in shadow.api is reused as a plain Python object, so validation and error messages stay the
same; nothing listens on the network. Films are copied directly instead of being passed through a request.
"""
from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

from desktop.client import Api, ApiError


class LocalApi(Api):
    local = True

    def __init__(self):
        super().__init__(url="in-process", token=os.environ.get("SHADOW_API_TOKEN", ""))
        from fastapi.testclient import TestClient

        from shadow.api import app

        self._client = TestClient(app, base_url="http://localhost", raise_server_exceptions=False)

    def _open(self, method: str, path: str, query=None, data=None, headers=None, timeout: float = 60):
        query = {k: v for k, v in (query or {}).items() if v not in (None, "")}
        headers = dict(headers or {})
        if self.token:
            headers["x-shadow-token"] = self.token
        response = self._client.request(method, path, params=query or None, content=data, headers=headers)
        if response.status_code >= 400:
            try:
                detail = response.json()["detail"]
            except Exception:
                detail = response.reason_phrase
            if isinstance(detail, list):
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}" for d in detail)
            raise ApiError(f"{response.status_code}: {detail}")
        return io.BytesIO(response.content)

    def upload_now(self, source: Path) -> str:
        from shadow import config

        config.INPUTS.mkdir(parents=True, exist_ok=True)
        target = config.unique_path(config.INPUTS / Path(source).name)
        shutil.copyfile(source, target)
        return target.relative_to(config.DATA).as_posix()

    def download_now(self, path: str, folder: Path) -> str:
        from shadow import config

        source = config.safe_path(path, roots=(config.OUTPUTS, config.REPORTS, config.JOBS, config.INPUTS))
        if not source.is_file():
            raise ApiError(f"404: No file {path}")
        folder.mkdir(parents=True, exist_ok=True)
        target = config.unique_path(folder / source.name)
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(source, partial)
        partial.replace(target)
        return str(target)
