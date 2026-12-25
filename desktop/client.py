"""HTTP client. Every request runs in a thread pool; callbacks run on the UI thread.

Standard library only, no Origin header (the API refuses browser-style requests), proxies ignored.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

DEFAULT_URL = "http://127.0.0.1:8600"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ApiError(Exception):
    pass


class _Task(QRunnable):
    def __init__(self, work, deliver):
        super().__init__()
        self.work, self.deliver = work, deliver

    def run(self) -> None:
        try:
            result, error = self.work(), None
        except ApiError as problem:
            result, error = None, str(problem)
        except Exception as problem:  # connection refused, timeout, unreadable file ...
            result, error = None, f"{type(problem).__name__}: {getattr(problem, 'reason', problem)}"
        try:
            self.deliver(result, error)
        except RuntimeError:  # the application is shutting down
            pass


class Api(QObject):
    finished = Signal(object, object, object)  # (callbacks, result, error)
    failed = Signal(str)  # errors nobody handled

    def __init__(self, url: str | None = None, token: str | None = None):
        super().__init__()
        self.url = url or os.environ.get("SHADOW_API_URL") or DEFAULT_URL
        self.token = token if token is not None else os.environ.get("SHADOW_API_TOKEN", "")
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.pending = 0
        self.finished.connect(self._dispatch)

    # --- blocking helpers, called only from pool threads ---
    def _open(self, method: str, path: str, query=None, data=None, headers=None, timeout: float = 60):
        url = self.url.rstrip("/") + urllib.parse.quote(path)
        query = {k: v for k, v in (query or {}).items() if v not in (None, "")}
        if query:
            url += "?" + urllib.parse.urlencode(query)
        headers = dict(headers or {})
        if self.token:
            headers["x-shadow-token"] = self.token
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            return _OPENER.open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read())["detail"]
            except Exception:
                detail = error.reason
            if isinstance(detail, list):  # FastAPI validation errors
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}" for d in detail)
            raise ApiError(f"{error.code}: {detail}") from None

    def request(self, method: str, path: str, query=None, body=None, timeout: float = 60):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} if data is not None else {}
        with self._open(method, path, query, data, headers, timeout) as response:
            return json.loads(response.read() or b"null")

    def upload_now(self, source: Path) -> str:
        """Streamed multipart upload: a movie is never held in memory."""
        boundary = uuid.uuid4().hex
        name = source.name.replace('"', "_").replace("\r", "_").replace("\n", "_")
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode()
        tail = f"\r\n--{boundary}--\r\n".encode()
        size = source.stat().st_size

        def body():
            yield head
            with source.open("rb") as handle:
                while block := handle.read(1 << 20):
                    yield block
            yield tail

        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}",
                   "Content-Length": str(len(head) + size + len(tail))}
        with self._open("POST", "/uploads", data=body(), headers=headers, timeout=1800) as response:
            return json.loads(response.read())["path"]

    def download_now(self, path: str, folder: Path) -> str:
        """Save a server file into `folder` without overwriting anything."""
        folder.mkdir(parents=True, exist_ok=True)
        name = Path(path.replace("\\", "/")).name
        target, index = folder / name, 2
        while target.exists():
            target = folder / f"{Path(name).stem} ({index}){Path(name).suffix}"
            index += 1
        partial = target.with_name(target.name + ".part")
        with self._open("GET", "/files/download", {"path": path}, timeout=600) as response:
            with partial.open("wb") as handle:
                while block := response.read(1 << 20):
                    handle.write(block)
        partial.replace(target)
        return str(target)

    # --- asynchronous interface used by widgets ---
    def run(self, work, ok=None, fail=None, owner: QObject | None = None) -> None:
        self.pending += 1
        callbacks = (ok, fail, owner)
        self.pool.start(_Task(work, lambda result, error: self.finished.emit(callbacks, result, error)))

    def get(self, url_path: str, ok=None, fail=None, owner=None, **query) -> None:
        self.run(lambda: self.request("GET", url_path, query), ok, fail, owner)

    def send(self, method: str, url_path: str, body=None, ok=None, fail=None, owner=None, timeout=600, **query):
        self.run(lambda: self.request(method, url_path, query, body, timeout), ok, fail, owner)

    def _dispatch(self, callbacks, result, error) -> None:
        ok, fail, owner = callbacks
        self.pending -= 1
        if owner is not None:
            from shiboken6 import isValid

            if not isValid(owner):
                return
        if error is None:
            if ok:
                ok(result)
        elif fail:
            fail(error)
        else:
            self.failed.emit(error)
