"""Read JSON/JSONL/CSV/TSV/Parquet, subtitle pairs, line-aligned text pairs and WAV+metadata into a dataset."""
from __future__ import annotations

import csv
import json
import re
import shutil
import time
import zipfile
from itertools import islice
from pathlib import Path
from typing import Iterator

import pysubs2

from shadow import config, db, registry
from shadow.datasets import store, validate

BATCH = 500
TABLE_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv", ".parquet"}
SUBTITLE_SUFFIXES = {".srt", ".ass", ".ssa", ".vtt"}
# Accepted spellings per field, first match wins; `params["fields"]` overrides.
ALIASES = {
    "zh": ("zh", "zh_CN", "zho_Hans", "chinese", "source_text"),
    "km": ("km", "khm_Khmr", "khmer", "text", "transcription", "sentence", "target_text"),
    "audio": ("audio", "path", "file", "wav", "filename", "id"),
    "speaker": ("speaker", "speaker_id", "client_id"),
    "source": ("source", "movie", "corpus"),
    "license": ("license",), "consent": ("consent",), "context": ("context",),
}


def rows(path: Path, columns: list[str] | None = None) -> Iterator[dict]:
    """Yield dicts from a table file. `columns` names the fields of a header-less CSV/TSV."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path.name} line {number}: {error.msg}") from None
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        data = data.get("data") if isinstance(data, dict) else data
        if not isinstance(data, list):
            raise ValueError(f"{path.name} must hold a list of records (or {{'data': [...]}})")
        yield from data
    elif suffix in (".csv", ".tsv"):
        options = {"delimiter": "\t", "quoting": csv.QUOTE_NONE} if suffix == ".tsv" else {}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle, fieldnames=columns, **options)
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError:
            raise ValueError("Parquet import needs pyarrow, which is only in the training image") from None
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=BATCH):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Unsupported dataset file type: {suffix or '(none)'}")


def _events(path: Path) -> list[tuple[float, float, str]]:
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            subs = pysubs2.load(str(path), encoding=encoding)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError(f"Could not decode subtitle file {path.name}")
    return sorted((e.start / 1000, e.end / 1000, " ".join(e.plaintext.split()))
                  for e in subs if not e.is_comment and e.plaintext.strip())


def pair_subtitles(zh_path: Path, km_path: Path, min_overlap: float = 0.5) -> list[dict]:
    """Give each Khmer event to the Chinese event it overlaps most (>= min_overlap of the shorter one)."""
    zh, km = _events(zh_path), _events(km_path)
    matched: dict[int, list[str]] = {}
    first = 0
    for start, end, text in km:
        while first < len(zh) and zh[first][1] < start - 30:
            first += 1
        best, best_overlap = None, 0.0
        for index in range(first, len(zh)):
            z_start, z_end, _ = zh[index]
            if z_start >= end:
                break
            overlap = min(end, z_end) - max(start, z_start)
            shorter = max(1e-3, min(end - start, z_end - z_start))
            if overlap > best_overlap and overlap / shorter >= min_overlap:
                best, best_overlap = index, overlap
        if best is not None:
            matched.setdefault(best, []).append(text)
    return [{"zh": zh[i][2], "km": " ".join(matched[i])} for i in sorted(matched)]


def parallel_lines(zh_path: Path, km_path: Path) -> Iterator[dict]:
    """Line-aligned text files (Moses / NTREX style)."""
    with zh_path.open(encoding="utf-8-sig") as zh, km_path.open(encoding="utf-8-sig") as km:
        count = 0
        while True:
            a, b = zh.readline(), km.readline()
            if not a and not b:
                return
            count += 1
            if not a or not b:
                raise ValueError(f"Line counts differ after line {count - 1}: files are not aligned")
            yield {"zh": a.strip(), "km": b.strip()}


def _alt_files(archive: Path, work: Path) -> tuple[Path, Path] | None:
    """The ALT parallel corpus zip: one `data_<lang>.txt` per language, lines keyed by sentence id."""
    with zipfile.ZipFile(archive) as bundle:
        names = {Path(n).name for n in bundle.namelist()}
    if not {"data_zh.txt", "data_khm.txt"} <= names:
        return None
    if not work.exists():
        registry.safe_extract(archive, work)
    return tuple(next(work.rglob(name)) for name in ("data_zh.txt", "data_khm.txt"))


def alt_rows(zh_path: Path, km_path: Path, articles: int | None = None) -> list[dict]:
    """Join on the sentence id `SNT.<article>.<number>`; each article is one source, so it stays in one split.
    `articles` keeps only the first N articles (by number), for a small set."""
    def read(path: Path) -> dict[str, str]:
        lines = (line.split("\t", 1) for line in path.read_text(encoding="utf-8-sig").split("\n"))
        return {p[0]: p[1].strip() for p in lines if len(p) == 2}

    zh, km = read(zh_path), read(km_path)
    order = sorted((k for k in zh if k in km), key=lambda k: [int(n) for n in re.findall(r"\d+", k)])
    if not order:
        raise ValueError("No sentence ids are shared by the Chinese and Khmer files")
    keep = list(dict.fromkeys(k.split(".")[1] for k in order))[:int(articles) if articles else None]
    wanted = set(keep)
    return [{"zh": zh[k], "km": km[k], "source": f"alt-{k.split('.')[1]}"} for k in order
            if k.split(".")[1] in wanted]


def _moses_pair(archive: Path, work: Path) -> tuple[Path, Path]:
    if not work.exists():
        registry.safe_extract(archive, work)
    files = [p for p in work.rglob("*") if p.is_file()]
    zh = [p for p in files if re.fullmatch(r"\.zh([_-]\w+)?", p.suffix)]
    km = [p for p in files if p.suffix == ".km"]
    if len(zh) != 1 or len(km) != 1:
        raise ValueError("A parallel archive must hold exactly one .zh* and one .km file")
    return zh[0], km[0]


def _source_rows(path: Path, kind: str, params: dict, work: Path) -> tuple[Iterator[dict], Path]:
    """Pick the reader. Returns (rows, folder that audio paths are relative to)."""
    if not path.exists():
        raise ValueError(f"No such file: {params['path']}")
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in TABLE_SUFFIXES | {".tsv"})
        if len(found) != 1:
            raise ValueError("A dataset folder needs exactly one metadata table (jsonl, json, csv, tsv)")
        path = found[0]
    suffix = path.suffix.lower()
    if kind != "translation":
        if suffix == ".wav":
            return iter([{"audio": path.name, "text": params.get("text", "")}]), path.parent
        return rows(path, params.get("columns")), path.parent
    if params.get("km_path"):
        other = config.safe_path(params["km_path"])
        if suffix in SUBTITLE_SUFFIXES:
            return iter(pair_subtitles(path, other, float(params.get("min_overlap", 0.5)))), path.parent
        return parallel_lines(path, other), path.parent
    if suffix == ".zip":
        if alt := _alt_files(path, work):
            return iter(alt_rows(*alt, params.get("articles"))), work
        return parallel_lines(*_moses_pair(path, work)), work
    if suffix in SUBTITLE_SUFFIXES:
        raise ValueError("Subtitle import needs both files: path (Chinese) and km_path (Khmer)")
    return rows(path, params.get("columns")), path.parent


def _field(row: dict, name: str, fields: dict) -> str:
    keys = (fields[name],) if name in fields else ALIASES[name]
    for key in keys:
        if row.get(key) not in (None, ""):
            return row[key] if name == "context" else str(row[key])
    return ""


def _convert(row: dict, kind: str, params: dict, base: Path, dataset: str) -> dict:
    if not isinstance(row, dict):
        raise ValueError("Every record must be an object")
    if isinstance(row.get("translation"), dict):  # Hugging Face translation layout
        row = {**row, **row["translation"]}
    fields = params.get("fields", {})
    item = {name: _field(row, name, fields) for name in ALIASES if name != "audio"}
    for name in ("source", "license", "consent", "speaker"):
        item[name] = (item[name] or str(params.get(name, ""))).strip()
    item["context"] = json.dumps(item["context"], ensure_ascii=False) if item["context"] else None
    item.update(audio="", audio_sha=None)
    if kind == "translation":
        return item
    item["zh"] = ""
    name = _field(row, "audio", fields)
    if not name:
        return item
    if not Path(name).suffix:
        name += ".wav"
    audio = base / name
    if not audio.is_file() and (base / "wavs" / name).is_file():
        audio = base / "wavs" / name
    audio = config.safe_path(audio.resolve(), roots=(base,))
    if not item["speaker"] and params.get("speaker_pattern"):
        match = re.search(params["speaker_pattern"], audio.name)
        item["speaker"] = match[1] if match else ""
    if audio.is_file():
        item["audio_sha"] = validate.file_sha(audio)
        item["audio"] = f"audio/{item['audio_sha'][:24]}{audio.suffix.lower()}"
        target = store.directory(dataset) / item["audio"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            shutil.copy2(audio, partial)
            partial.replace(target)
    else:
        item["audio"] = f"audio/missing/{audio.name}"
    return item


def _insert(job_id: str, dataset: str, batch: list[dict], done: int) -> None:
    """Records and the resume position are committed together, so a retry never duplicates rows."""
    with db.session() as c:
        for item in batch:
            names = ["dataset", *item, "updated_at"]
            c.execute(f"INSERT INTO dataset_records({','.join(names)}) VALUES({','.join('?' * len(names))})",
                      (dataset, *item.values(), time.time()))
        c.execute("INSERT OR REPLACE INTO dataset_imports VALUES(?,?)", (job_id, done))


def run_import(params: dict, job_id: str, work: Path, check=lambda: None, progress=lambda count: None) -> dict:
    kind = params.get("kind", "translation")
    dataset = store.create(params["dataset"], kind)["name"]
    path = config.safe_path(params["path"])
    source, base = _source_rows(path, kind, params, work / "extracted")
    # Audio tables and ALT name their own sources; a file name would hide a missing one.
    params = {**params, "source": params.get("source") or ("" if kind != "translation" else path.stem)}
    with db.session() as c:
        row = c.execute("SELECT done FROM dataset_imports WHERE job_id=?", (job_id,)).fetchone()
    done = row["done"] if row else 0
    stream = islice(source, done, None)
    while batch := list(islice(stream, BATCH)):
        check()
        done += len(batch)
        _insert(job_id, dataset, [_convert(r, kind, params, base, dataset) for r in batch], done)
        progress(done)
    if not done:
        raise ValueError("No records were found in the file")
    return {"dataset": dataset, "kind": kind, "imported": done}
