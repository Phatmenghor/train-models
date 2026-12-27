"""Gemini router: the user's own API keys, routed within each one's limits, for dialogue translation.

Keys live in one owner-only file under the data folder and never appear in logs, errors or API replies.
A rate-limited account waits as long as Google asks; rotation is for availability, not for exceeding limits
(Google counts quota per project, so two keys of one project share it).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from shadow import config
from shadow.evaluation import translation_checks as checks

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# The newest stable Flash model the key offers, else Flash-Lite; SHADOW_GEMINI_MODEL overrides.
MODEL_PATTERNS = (r"gemini-(\d+(?:\.\d+)?)-flash", r"gemini-(\d+(?:\.\d+)?)-flash-lite")
BATCH_LINES = 40
TIMEOUT_SECONDS = 180
_LOCK = threading.Lock()
_KEY = re.compile(r"[A-Za-z0-9_.\-]{20,200}")


class GeminiError(RuntimeError):
    """A failure that is safe to show: it never carries a key or a request."""


class Unavailable(GeminiError):
    """No account can take the request now; `retry_after` is when one can."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def _path() -> Path:
    return config.DATA / "secrets" / "gemini_accounts.json"


def _load() -> list[dict]:
    try:
        return json.loads(_path().read_text(encoding="utf-8"))["accounts"]
    except (OSError, ValueError, KeyError):
        return []


def _save(accounts: list[dict]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump({"accounts": accounts}, stream)
    os.replace(temporary, path)


def public(account: dict) -> dict:
    """An account as shown to the interface: the key is reduced to its last four characters."""
    shown = {k: v for k, v in account.items() if k != "key"}
    shown["key_hint"] = "…" + account["key"][-4:]
    cooling = account.get("cooldown_until", 0) - time.time()
    shown["cooldown_seconds"] = max(0, round(cooling))
    shown["state"] = ("disabled" if not account["enabled"] else "bad_key" if account.get("bad_key")
                      else "cooling" if cooling > 0 else "available")
    return shown


def accounts() -> list[dict]:
    return [public(a) for a in _load()]


def add(name: str, key: str, priority: int = 1, concurrency: int = 2) -> dict:
    key = key.strip()
    if not _KEY.fullmatch(key):
        raise ValueError("That does not look like a Gemini API key")
    with _LOCK:
        stored = _load()
        if any(a["key"] == key for a in stored):
            raise ValueError("This key is already added")
        account = {"id": secrets.token_hex(4), "name": name.strip() or "Gemini", "key": key, "enabled": True,
                   "priority": int(priority), "concurrency": max(1, int(concurrency)),
                   "requests": 0, "failures": 0, "tokens": 0, "cooldown_until": 0, "bad_key": False}
        _save([*stored, account])
    return public(account)


def update(account_id: str, **changes) -> dict:
    """Rename, enable, disable, re-prioritise, or reconnect with a new key."""
    allowed = {"name", "enabled", "priority", "concurrency", "key"}
    if "key" in changes and not _KEY.fullmatch(changes["key"]):
        raise ValueError("That does not look like a Gemini API key")
    if set(changes) - allowed:
        raise ValueError(f"Cannot change {sorted(set(changes) - allowed)}")
    with _LOCK:
        stored = _load()
        for account in stored:
            if account["id"] == account_id:
                account.update(changes)
                if "key" in changes:
                    account.update(bad_key=False, cooldown_until=0)
                _save(stored)
                return public(account)
    raise KeyError(account_id)


def remove(account_id: str) -> None:
    with _LOCK:
        stored = _load()
        kept = [a for a in stored if a["id"] != account_id]
        if len(kept) == len(stored):
            raise KeyError(account_id)
        _save(kept)


def configured() -> bool:
    return any(a["enabled"] and not a.get("bad_key") for a in _load())


def _record(account_id: str, *, tokens: int = 0, failed: bool = False, cooldown: float = 0.0,
            bad_key: bool | None = None) -> None:
    with _LOCK:
        stored = _load()
        for account in stored:
            if account["id"] == account_id:
                account["requests"] += 1
                account["failures"] += failed
                account["tokens"] += tokens
                if cooldown:
                    account["cooldown_until"] = time.time() + cooldown
                if bad_key is not None:
                    account["bad_key"] = bad_key
        _save(stored)


def _http(key: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{BASE_URL}/{path}", data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


def _retry_delay(error: urllib.error.HTTPError) -> float:
    """Seconds Google asks us to wait, from the error body or header; a minute if it does not say."""
    try:
        for detail in json.load(error)["error"].get("details", []):
            if detail.get("retryDelay"):
                return float(detail["retryDelay"].rstrip("s"))
    except (ValueError, KeyError, AttributeError):
        pass
    value = (error.headers or {}).get("Retry-After")
    return float(value) if value and value.isdigit() else 60.0


def call(path: str, body: dict | None = None, *, account_id: str | None = None) -> dict:
    """Send one request through the best available account, moving on when one cannot serve it."""
    stored = [a for a in _load() if a["enabled"] and not a.get("bad_key") and a["id"] == (account_id or a["id"])]
    if not stored:
        raise Unavailable("No usable Gemini account; add or reconnect one in the Gemini screen")
    ready = sorted((a for a in stored if a.get("cooldown_until", 0) <= time.time()),
                   key=lambda a: (a["priority"], a["requests"]))
    problem = "every account is waiting out a rate limit"
    for account in ready:
        for attempt in range(3):
            try:
                reply = _http(account["key"], path, body)
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    _record(account["id"], failed=True, cooldown=_retry_delay(error))
                    problem = "rate limit reached"
                    break
                if error.code in (401, 403):
                    _record(account["id"], failed=True, bad_key=True)
                    problem = "a key was rejected"
                    break
                if error.code < 500:
                    _record(account["id"], failed=True)
                    raise GeminiError(f"Gemini refused the request (HTTP {error.code})") from None
                problem = f"Gemini error HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError, OSError):
                problem = "no connection to Gemini"
            else:
                _record(account["id"], tokens=reply.get("usageMetadata", {}).get("totalTokenCount", 0))
                return reply
            _record(account["id"], failed=True)
            time.sleep(2 ** attempt)
    waits = [a.get("cooldown_until", 0) - time.time() for a in _load() if a["enabled"] and not a.get("bad_key")]
    raise Unavailable(f"Gemini is unavailable: {problem}", max(0.0, min(waits)) if waits else None)


def models(account_id: str | None = None) -> list[str]:
    reply = call("models?pageSize=200", account_id=account_id)
    return sorted(m["name"].removeprefix("models/") for m in reply.get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", []))


def choose_model(available: list[str]) -> str:
    wanted = os.environ.get("SHADOW_GEMINI_MODEL")
    if wanted:
        return wanted
    for pattern in MODEL_PATTERNS:
        matches = [(float(found[1]), name) for name in available if (found := re.fullmatch(pattern, name))]
        if matches:
            return max(matches)[1]
    raise GeminiError("These accounts offer no suitable Gemini model")


def generate(model: str, instruction: str, prompt: str, schema: dict) -> object:
    reply = call(f"models/{model}:generateContent", {
        "systemInstruction": {"parts": [{"text": instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json", "responseSchema": schema}})
    try:
        parts = reply["candidates"][0]["content"]["parts"]
        return json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    except (KeyError, IndexError, ValueError):
        raise GeminiError("Gemini returned no usable answer") from None


LANGUAGES = {"km": "natural spoken Cambodian Khmer", "en": "natural spoken English"}
STYLES = {"cinematic": "professional movie dubbing", "modern": "modern everyday conversation",
          "historical": "historical Chinese drama", "romance": "romantic drama", "family": "family drama",
          "comedy": "comedy", "action": "action film", "formal": "respectful, formal speech"}
EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "excited", "surprised", "serious", "whisper")
# A draft whose estimated speaking time passes its budget by more than this is sent back to be shortened.
TOO_LONG = 1.15
_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["id", "text", "emotion"],
                                      "properties": {"id": {"type": "INTEGER"}, "text": {"type": "STRING"},
                                                     "emotion": {"type": "STRING", "enum": list(EMOTIONS)}}}}


def instruction(target: str, style: str) -> str:
    text = (f"You are a screenplay translator and dubbing director. Translate Mandarin film dialogue into "
            f"{LANGUAGES[target]} for {STYLES.get(style, STYLES['cinematic'])}, as a voice actor would perform it. "
            "Translate meaning and intention, not word order. Keep names, numbers, negations and questions. "
            "Use the same name for a character and the same terms everywhere. Each line has a time budget in "
            "seconds: when a natural line would not fit, say it shorter without losing essential meaning. "
            "Work out from the whole scene who is speaking to whom and how they are related. For each line also give "
            "the emotion the actor should perform. Add nothing. Return one item per requested id and no others.")
    if target == "km":
        text += (" Choose pronouns and politeness from how the speakers are related in the story, not from "
                 "their sex alone. Drop an obvious subject, avoid stiff written forms, and use particles only "
                 "where a native speaker would.")
    return text


def translate(lines: list[dict], *, target: str = "km", style: str = "cinematic",
              glossary: dict[str, str] | None = None, characters: str | None = None,
              context: list[dict] | None = None, review: bool = True, model: str | None = None,
              emotions: dict[int, str] | None = None) -> dict[int, str]:
    """{id: translation} for lines of {id, zh, speaker, seconds}. Lines Gemini leaves out are asked once more.
    `emotions`, when given, is filled with {id: emotion}.

    Successful batches are cached, so a resumed job does not pay for them again.
    """
    model = model or choose_model(models())
    header = {"glossary": {k: v for k, v in (glossary or {}).items() if any(k in s["zh"] for s in lines)},
              "characters": characters, "earlier_dialogue": context or []}
    cache = config.DATA / "cache" / "gemini"

    def ask(wanted: list[dict], task: str, drafts: dict[int, str] | None = None) -> dict[int, str]:
        payload = {**header, "task": task,
                   "lines": [{**line, **({"draft": drafts[line["id"]]} if drafts else {})} for line in wanted]}
        prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(f"{model}\n{instruction(target, style)}\n{prompt}".encode()).hexdigest()
        stored = cache / f"{digest}.json"
        if stored.is_file():
            answer = json.loads(stored.read_text(encoding="utf-8"))
        else:
            ids = {line["id"] for line in wanted}
            answer = [item for item in generate(model, instruction(target, style), prompt, _SCHEMA)
                      if item.get("id") in ids and str(item.get("text", "")).strip()]
            if {item["id"] for item in answer} == ids:
                cache.mkdir(parents=True, exist_ok=True)
                stored.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        if emotions is not None:
            emotions.update({item["id"]: item["emotion"] for item in answer if item.get("emotion") in EMOTIONS})
        return {item["id"]: item["text"].strip() for item in answer}

    done = ask(lines, "Translate every line.")
    missing = [line for line in lines if line["id"] not in done]
    if missing:
        done |= ask(missing, "These lines were left out. Translate every one.")
    if review and done:
        checked = [line for line in lines if line["id"] in done]
        done |= ask(checked, "Review each draft against its Mandarin line and the scene. Correct wrong, missing, "
                    "repeated, unnatural or too long wording and wrong pronouns; return a good draft unchanged.", done)
    long = [line for line in lines if line["id"] in done
            and checks.estimated_seconds(done[line["id"]]) > line["seconds"] * TOO_LONG]
    if long:
        shorter = ask(long, "Each draft takes longer to say than its seconds allow. Say the same thing shorter, "
                      "keeping names, numbers, negations and the question.", done)
        for line in long:  # a rewrite wins only when it is really shorter and introduces no new fault
            old, new = done[line["id"]], shorter.get(line["id"], "")
            faults = lambda text: set(checks.check(line["zh"], text, line["seconds"])) - {"too_long_for_timing"}
            if new and checks.estimated_seconds(new) < checks.estimated_seconds(old) and faults(new) <= faults(old):
                done[line["id"]] = new
    return done
