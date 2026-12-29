"""Gemini translation of a whole film: one compact request (several for a very long film, a few at a time),
backoff, and a per-job cache.

Only text leaves the computer. Every finished batch is written to <job>/translation_cache/ straight away, so a
pause, a crash or a switch to the Gemini web app never loses or repeats translated lines.
"""
from __future__ import annotations

import json
import queue
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from shadow import gemini
from shadow.evaluation import translation_checks as checks
from shadow.text import khmer

BATCH_LINES, MIN_BATCH, MAX_BATCH = 200, 20, 800  # a reply for this many arrives well inside the time limit
WORKERS, MAX_WORKERS = 2, 4
CONTEXT_LINES = 3
STAGGER_SECONDS = 0.5
BACKOFF_SECONDS = (5.0,)  # per model, then the next model in the chain
MAX_QUOTA_WAIT = 180.0
CACHE_DIR = "translation_cache"


class Stopped(Exception):
    """The job is stopping; a waiting worker gives up quietly."""


def settings(params: dict) -> tuple[int, int]:
    batch = int(params.get("translate_batch") or BATCH_LINES)
    workers = int(params.get("translate_workers") or WORKERS)
    return max(MIN_BATCH, min(batch, MAX_BATCH)), max(1, min(workers, MAX_WORKERS))


def batches(segments: list[dict], size: int) -> list[list[int]]:
    """Fixed chunks of segment positions, so batch 6 of 13 means the same lines before and after a resume."""
    positions = [i for i, segment in enumerate(segments) if not segment.get("km_manual")]
    return [positions[i:i + size] for i in range(0, len(positions), size)]


def context(segments: list[dict], first: int, name) -> list[dict]:
    """The lines just before a batch, for names, pronouns and tone. Never translated again."""
    return [{"speaker": name(s), "zh": s["zh"], "km": s.get("km", ""), "do_not_retranslate": True}
            for s in segments[max(0, first - CONTEXT_LINES):first]]


# --- cache --------------------------------------------------------------------------------------------

def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_batch(folder: Path, number: int, fingerprint: str, lines: list[dict]) -> None:
    path = folder / CACHE_DIR / f"batch_{number:03d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = _read(path)
    kept = {line["id"]: line for line in stored.get("lines", [])} if stored.get("fingerprint") == fingerprint else {}
    for line in lines:
        kept[line["id"]] = {key: line.get(key) for key in ("id", "zh", "km", "emotion", "translated_by", "provider")}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"fingerprint": fingerprint, "lines": list(kept.values())}, ensure_ascii=False,
                                    indent=1), encoding="utf-8")
    temporary.replace(path)


def apply(segment: dict, item: dict, slot: float) -> None:
    """Put one translation on its line."""
    segment["km"] = khmer.normalize(item["km"])
    segment["translation_flags"] = checks.check(segment["zh"], segment["km"], slot)
    segment["translated_by"], segment["provider"] = item["translated_by"], item["provider"]
    if item.get("emotion") in gemini.EMOTIONS and not segment.get("emotion_manual"):
        segment["emotion"] = item["emotion"]
    segment.pop("audio", None)


def restore(folder: Path, segments: list[dict], fingerprint: str, slot) -> int:
    """Fill untranslated lines from cached batches of the same settings and the same Mandarin."""
    cached = {}
    for path in sorted((folder / CACHE_DIR).glob("batch_*.json")):
        stored = _read(path)
        if stored.get("fingerprint") == fingerprint:
            cached.update({line["id"]: line for line in stored.get("lines", [])})
    restored = 0
    for index, segment in enumerate(segments):
        item = cached.get(segment["id"])
        if not segment.get("km") and item and item.get("km") and item.get("zh") == segment["zh"]:
            apply(segment, item, slot(index))
            restored += 1
    return restored


# --- retry and run ------------------------------------------------------------------------------------

def pause(stop: threading.Event, seconds: float) -> None:
    if stop.wait(seconds):
        raise Stopped


def with_retry(request, models: list[str], *, stop: threading.Event, report, start: int = 0):
    """`request(model)` with exponential backoff and jitter, then the next model. Returns (answer, position).

    A rejected key or a refused request is raised at once: trying again cannot help."""
    last, silent = None, 0
    for position in range(min(start, len(models) - 1), len(models)):
        model = models[position]
        if reason := gemini.unavailable_reason(model):
            report(f"{model} skipped: {reason}")
            continue
        # Two bigger models said nothing: go straight to the high-quota ones, which usually still answer.
        if silent >= 2 and gemini.model_class(model) != "lite" \
                and any(gemini.model_class(later) == "lite" for later in models[position + 1:]):
            continue
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            if stop.is_set():
                raise Stopped
            began = time.monotonic()
            try:
                return request(model), position
            except gemini.GeminiError as error:
                last = error
                status = getattr(error, "status", None)
                note = f"(translation pass, {gemini.outcome(error)} after {time.monotonic() - began:.0f} s)"
                if gemini.spent(model, error):
                    report(f"{model}: {error}; {gemini.unavailable_reason(model)} {note}")
                    break
                if status in (401, 403) or re.search(r"HTTP 4(?!29)\d\d", str(error)):
                    raise
                if status is None and "HTTP" not in str(error):
                    # No answer within the limit: the next model at once.
                    silent += 1
                    if silent >= gemini.MAX_SILENT_MODELS:
                        raise
                    break
                if attempt == len(BACKOFF_SECONDS):
                    break
                delay = BACKOFF_SECONDS[attempt]
                delay += random.uniform(0, delay / 2)
                report(f"{model}: {error}. Retry {attempt + 1}/{len(BACKOFF_SECONDS)} in {delay:.0f} s {note}")
                pause(stop, delay)
        if position + 1 < len(models):
            report(f"{model}: {last}. Trying {models[position + 1]} {note}")
    if last is None:
        raise gemini.Unavailable("Every Gemini model has used up its quota", status=429)
    raise last


def run(segments: list[dict], todo: list[tuple[int, list[dict], list[dict]]], *, workers: int, options: dict,
        check, report, done) -> Exception | None:
    """Translate `todo` = [(batch number, lines, context)], `workers` at a time.

    A request that keeps failing, or comes back short, is split into two halves once.
    `done(number, {id: khmer}, {id: emotion}, model)` and `report(message)` are called on this thread. After a
    batch fails for good no new one starts; those in flight are still collected. Returns that first failure."""
    stop, messages, shared = threading.Event(), queue.Queue(), {"model": 0, "models": []}
    lock = threading.Lock()

    def ask(lines, before, emotions) -> tuple[dict, str]:
        began = time.monotonic()
        translated, position = with_retry(
            lambda model: gemini.translate(lines, model=model, context=before, emotions=emotions, **options),
            shared["models"], stop=stop, report=messages.put, start=shared["model"])
        shared["model"] = position  # later requests start with the model that answered
        messages.put(f"Gemini translation ({shared['models'][position]}): HTTP 200 after {time.monotonic() - began:.0f} s")
        return translated, shared["models"][position]

    def work(lines, before):
        with lock:  # one model list for all workers
            if not shared["models"]:
                shared["models"] = with_retry(lambda _: gemini.ranked_models(gemini.models()), [""], stop=stop,
                                              report=messages.put)[0]
                messages.put(f"Gemini models found, best first: {', '.join(shared['models'][:5])}")
        emotions, translated, model, error = {}, {}, "", None
        try:
            translated, model = ask(lines, before, emotions)
        except gemini.GeminiError as caught:
            silent = getattr(caught, "status", None) is None and "HTTP" not in str(caught)
            if len(lines) < 2 * MIN_BATCH or silent or getattr(caught, "status", None) in (401, 402, 403, 429):
                raise
            error = caught
        rest = [line for line in lines if line["id"] not in translated]
        if rest and len(lines) >= 2 * MIN_BATCH:
            messages.put(f"{len(rest)} of {len(lines)} lines missing; asking again in two halves")
            middle, error = (len(rest) + 1) // 2, None
            for half in (rest[:middle], rest[middle:]):
                if not half:
                    continue
                earlier = [{"speaker": line["speaker"], "zh": line["zh"], "km": translated.get(line["id"], "")}
                           for line in lines if line["id"] < half[0]["id"]][-CONTEXT_LINES:]
                try:
                    more, model = ask(half, earlier or before, emotions)
                    translated.update(more)
                except gemini.GeminiError as caught:
                    error = caught
                    break
        if error and not translated:
            raise error
        return translated, emotions, model, error

    waiting, running, failure = list(todo), {}, None
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        while running or (waiting and failure is None):
            check()
            if waiting and failure is None and len(running) < workers:
                number, lines, before = waiting.pop(0)
                running[executor.submit(work, lines, before)] = number
            finished, _ = wait(running, timeout=STAGGER_SECONDS, return_when=FIRST_COMPLETED)
            while not messages.empty():
                report(messages.get())
            for future in finished:
                number = running.pop(future)
                try:
                    translated, emotions, model, error = future.result()
                except gemini.GeminiError as caught:
                    failure = failure or caught
                    continue
                done(number, translated, emotions, model)
                failure = failure or error
    finally:
        stop.set()
        executor.shutdown(wait=False, cancel_futures=True)
    while not messages.empty():
        report(messages.get())
    return failure
