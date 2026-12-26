"""Fetch a small sample of a large speech corpus without downloading the whole archive.

The result is a folder with `metadata.jsonl` and `wavs/`, ready for `dataset_import`. Text, speaker ids and
audio come unchanged from the publisher; consent is stated only as far as the publisher states it.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from shadow import config

AGENT = {"User-Agent": "shadow-ai-studio"}
MAX_CLIPS = 500


def _open(url: str, headers: dict | None = None):
    if config.is_offline():
        raise RuntimeError(
            f"Offline mode is active (SHADOW_OFFLINE=1); refusing dataset download from {url}"
        )
    if not url.startswith("https://"):
        raise ValueError(f"Refusing a non-HTTPS data source: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={**AGENT, **(headers or {})}), timeout=120)


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, using HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with _open(url, {"Range": "bytes=0-0"}) as response:
            if response.status != 206:
                raise RuntimeError("The server does not support partial downloads")
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def _range(self, start: int, end: int, attempts: int = 5) -> bytes:
        """OpenSLR answers 503 when asked too quickly, so back off and try again."""
        for attempt in range(attempts):
            try:
                with _open(self.url, {"Range": f"bytes={start}-{end}"}) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503) or attempt == attempts - 1:
                    raise
                time.sleep(5 * 2 ** attempt)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size or not len(buffer):
            return 0
        end = min(self.size, self.position + len(buffer)) - 1
        data = self._range(self.position, end)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def _write(folder: Path, records: list[dict]) -> None:
    partial = folder / "metadata.part"
    partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    partial.replace(folder / "metadata.jsonl")


def fleurs(spec: dict, folder: Path, language: str, limit: int, progress) -> list[dict]:
    """The first `limit` recordings of a split's archive; the stream is closed once they are read."""
    base = f"{spec['base']}/{spec['revision']}/data/{language}"
    split = spec["split"]
    with _open(f"{base}/{split}.tsv") as response:
        # id, file, raw transcription, normalized transcription, characters, samples, gender
        table = {r[1]: r for line in response.read().decode("utf-8").splitlines() if len(r := line.split("\t")) >= 3}
    records: list[dict] = []
    with _open(f"{base}/audio/{split}.tar.gz") as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or name not in table:
                continue
            (folder / "wavs" / name).write_bytes(archive.extractfile(member).read())
            row = table[name]
            records.append({"audio": name, "text": row[2], "source": f"fleurs-{language}-{row[0]}",
                            "license": spec["license"], "corpus_split": split,
                            "gender": row[6] if len(row) > 6 else ""})
            progress(len(records) / limit, name)
            if len(records) == limit:
                break
    return records


def openslr42(spec: dict, folder: Path, language: str, limit: int, progress) -> list[dict]:
    """A few recordings from each of several speakers, read out of the remote zip."""
    with zipfile.ZipFile(io.BufferedReader(RangeFile(spec["url"]), buffer_size=1 << 20)) as archive:
        members = {Path(n).name: n for n in archive.namelist()}
        index = archive.read(members["line_index.tsv"]).decode("utf-8-sig")
        speakers: dict[str, list[tuple[str, str]]] = {}
        for line in index.splitlines():
            parts = [p.strip() for p in line.split("\t") if p.strip()]
            if len(parts) < 2:
                continue
            name, text = f"{parts[0]}.wav", parts[-1]
            if name in members and (match := re.match(spec["speaker_pattern"], name)):
                speakers.setdefault(match[1], []).append((name, text))
        if not speakers:
            raise RuntimeError("line_index.tsv does not have the expected layout")
        chosen: list[tuple[str, str, str]] = []
        for turn in range(max(map(len, speakers.values()))):
            for speaker in sorted(speakers)[:spec["speakers"]]:
                if turn < len(speakers[speaker]) and len(chosen) < limit:
                    chosen.append((speaker, *sorted(speakers[speaker])[turn]))
            if len(chosen) >= limit:
                break
        records = []
        for speaker, name, text in chosen:
            (folder / "wavs" / name).write_bytes(archive.read(members[name]))
            records.append({"audio": name, "text": text, "speaker": f"openslr42-{speaker}",
                            "source": f"openslr42-{speaker}", "license": spec["license"], "consent": spec["consent"]})
            progress(len(records) / len(chosen), name)
    return records


READERS = {"fleurs": fleurs, "openslr42": openslr42}


def fetch(spec: dict, folder: Path, limit: int, language: str = "", progress=lambda fraction, name: None) -> dict:
    if not 1 <= limit <= MAX_CLIPS:
        raise ValueError(f"limit must be between 1 and {MAX_CLIPS}")
    languages = spec.get("languages", [""])
    if language not in languages:
        raise ValueError(f"language must be one of {languages}")
    folder = folder / "-".join(filter(None, ("sample", language, str(limit))))
    if not (folder / "metadata.jsonl").exists():
        if config.is_offline():
            raise RuntimeError(
                f"Offline mode is active (SHADOW_OFFLINE=1); refusing dataset download for {spec.get('reader', 'sample')}"
            )
        (folder / "wavs").mkdir(parents=True, exist_ok=True)
        records = READERS[spec["reader"]](spec, folder, language, limit, progress)
        if not records:
            raise RuntimeError("No recordings were found in the source")
        _write(folder, records)
    count = sum(1 for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line)
    return {"folder": folder, "clips": count}
