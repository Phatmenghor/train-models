"""Gemini router: the user's own API keys, routed within each one's limits, for dialogue translation.

Keys live in one owner-only file under the data folder and never appear in logs, errors or API replies.
A rate-limited account waits as long as Google asks; rotation is for availability, not for exceeding limits
(Google counts quota per project, so two keys of one project share it).
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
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

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# The newest stable Flash model the key offers, else Flash-Lite; SHADOW_GEMINI_MODEL overrides.
# gemini-4-helium was preferred over gemini-3.6-flash on 27 of 42 film lines (2 the other way, AI judge).
MODEL_PATTERNS = (r"gemini-(4)-helium", r"gemini-(\d+(?:\.\d+)?)-flash", r"gemini-(\d+(?:\.\d+)?)-flash-lite")
TIMEOUT_SECONDS = 90  # then the next model, and after that Gemini Web
OPTIONAL_TIMEOUT = 50  # a pass the film can do without: one retry, then skip
_LOCK = threading.Lock()
_KEY = re.compile(r"[A-Za-z0-9_.\-]{20,200}")


class GeminiError(RuntimeError):
    """A failure that is safe to show: it never carries a key or a request."""

    status: int | None = None


class Unavailable(GeminiError):
    """No account can take the request now; `retry_after` is when one can. `status` is the HTTP code and
    `quota` which limit a 429 named (RPM, TPM or RPD)."""

    def __init__(self, message: str, retry_after: float | None = None, status: int | None = None,
                 quota: str = ""):
        super().__init__(message)
        self.retry_after, self.status, self.quota = retry_after, status, quota


def describe(status: int | None, quota: str = "") -> str:
    if status == 429:
        return f"429 RESOURCE_EXHAUSTED: {quota or 'rate'} limit reached"
    if status in (401, 403):
        return f"{status}: a key was rejected (API key, billing or permission problem)"
    if status == 503:
        return "Gemini error HTTP 503: Google's servers are busy (temporary)"
    return f"Gemini error HTTP {status}" if status else "no answer from Gemini"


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
            bad_key: bool | None = None, model: str = "") -> None:
    with _LOCK:
        stored = _load()
        for account in stored:
            if account["id"] == account_id:
                account["requests"] += 1
                account["failures"] += failed
                account["tokens"] += tokens
                if cooldown and model:  # Google counts quota for each model separately
                    account.setdefault("model_cooldowns", {})[model] = time.time() + cooldown
                elif cooldown:
                    account["cooldown_until"] = time.time() + cooldown
                if bad_key is not None:
                    account["bad_key"] = bad_key
        _save(stored)


_waiting = threading.local()


@contextmanager
def optional(name: str, log, seconds: float = OPTIONAL_TIMEOUT):
    """A shorter wait for a pass the job can do without; `log(message, level)` hears of every failed request."""
    before = getattr(_waiting, "pass_", None)
    _waiting.pass_ = (name, log, seconds)
    try:
        yield
    finally:
        _waiting.pass_ = before


def _http(key: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{BASE_URL}/{path}", data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=(getattr(_waiting, "pass_", None) or (None, None, TIMEOUT_SECONDS))[2]) as response:
        return json.load(response)


def _limit(error: urllib.error.HTTPError) -> tuple[float, str]:
    """(seconds Google asks us to wait, which quota ran out); a minute and "" if it does not say."""
    delay, quota = None, ""
    try:
        for detail in json.load(error)["error"].get("details", []):
            if detail.get("retryDelay"):
                delay = float(detail["retryDelay"].rstrip("s"))
            for violation in detail.get("violations", []):
                name = str(violation.get("quotaId", ""))
                quota = ("RPD" if "PerDay" in name else "TPM" if "Token" in name
                         else "RPM" if "PerMinute" in name else quota)
    except (ValueError, KeyError, AttributeError):
        pass
    if delay is None:
        value = (error.headers or {}).get("Retry-After")
        delay = float(value) if value and value.isdigit() else 60.0
    return delay, quota


def call(path: str, body: dict | None = None, *, account_id: str | None = None) -> dict:
    """Send one request through the best available account, moving on when one cannot serve it."""
    stored = [a for a in _load() if a["enabled"] and not a.get("bad_key") and a["id"] == (account_id or a["id"])]
    if not stored:
        rejected = any(a.get("bad_key") for a in _load())
        raise Unavailable("No usable Gemini account; add or reconnect one in the Gemini screen",
                          status=403 if rejected else None)
    model = found[1] if (found := re.match(r"models/([^:?]+):", path)) else ""

    def cooling_until(account: dict) -> float:
        return max(account.get("cooldown_until", 0), account.get("model_cooldowns", {}).get(model, 0))

    ready = sorted((a for a in stored if cooling_until(a) <= time.time()), key=lambda a: (a["priority"], a["requests"]))
    problem, status, quota = "every account is waiting out a rate limit", 429, ""
    for account in ready:
        try:
            reply = _http(account["key"], path, body)
        except urllib.error.HTTPError as error:
            status, quota = error.code, ""
            if error.code == 429:
                delay, quota = _limit(error)
                _record(account["id"], failed=True, cooldown=delay, model=model)
                problem = describe(429, quota)
                continue
            if error.code in (401, 403):
                _record(account["id"], failed=True, bad_key=True)
                problem = describe(error.code)
                continue
            _record(account["id"], failed=True)
            if error.code < 500:
                refused = GeminiError(f"Gemini refused the request (HTTP {error.code})")
                refused.status = error.code
                raise refused from None
            problem = describe(error.code)
        except (urllib.error.URLError, TimeoutError, OSError):
            _record(account["id"], failed=True)
            problem, status = describe(None), None
        else:
            _record(account["id"], tokens=reply.get("usageMetadata", {}).get("totalTokenCount", 0))
            return reply
    waits = [cooling_until(a) - time.time() for a in _load() if a["enabled"] and not a.get("bad_key")]
    raise Unavailable(f"Gemini is unavailable: {problem}", max(0.0, min(waits)) if waits else None, status, quota)


def models(account_id: str | None = None) -> list[str]:
    reply = call("models?pageSize=200", account_id=account_id)
    return sorted(m["name"].removeprefix("models/") for m in reply.get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", []))


# Newest and strongest free-tier models first, then the larger daily allowances (the owner's AI Studio limits,
# 2026-12-29). Paid-only models are deliberately absent. A model that answers 429 is skipped for the run.
PREFERRED_MODELS = ("gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash",
                    "gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                    "gemini-2.5-flash-lite")
# small token allowance: only for short rewrites, after every model above
SHORT_PASS_MODELS = ("gemma-4-31b-it", "gemma-4-26b-a4b-it")
# models that said 429 or 402 during this run, with why; cleared when a new run starts
exhausted: dict[str, str] = {}


def new_run() -> None:
    exhausted.clear()


def spent(model: str, error: Exception) -> bool:
    """A quota (429) or billing (402) refusal: this model is left alone for the rest of the run."""
    status = getattr(error, "status", None)
    if status not in (402, 429):
        return False
    exhausted[model] = f"HTTP {status}" + (f" {quota}" if (quota := getattr(error, "quota", "")) else "")
    return True


def ranked_models(available: list[str]) -> list[str]:
    """The models to try, best first. A model named in SHADOW_GEMINI_MODEL leads; accounts offering none of the
    preferred ones fall back to the newest Flash, then Flash-Lite."""
    wanted = os.environ.get("SHADOW_GEMINI_MODEL")
    ranked = [wanted] if wanted else []
    if preferred := [name for name in PREFERRED_MODELS if name in available and name != wanted]:
        return ranked + preferred
    for pattern in MODEL_PATTERNS:
        matches = [(float(found[1]), name) for name in available if (found := re.fullmatch(pattern, name))]
        ranked += [name for _, name in sorted(matches, reverse=True) if name != wanted]
    if not ranked:
        raise GeminiError("These accounts offer no suitable Gemini model")
    return ranked


def choose_model(available: list[str]) -> str:
    return ranked_models(available)[0]


def generate(model: str, instruction: str, prompt: str) -> str:
    began = time.monotonic()
    try:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3}}
        if model.startswith("gemma"):  # not every Gemma takes a system instruction
            body["contents"][0]["parts"].insert(0, {"text": instruction})
        else:
            body["systemInstruction"] = {"parts": [{"text": instruction}]}
        reply = call(f"models/{model}:generateContent", body)
    except GeminiError as error:
        spent(model, error)
        if current := getattr(_waiting, "pass_", None):
            current[1](f"Gemini {current[0]} ({model}): {outcome(error)} after {time.monotonic() - began:.0f} s",
                       "warning")
        raise
    if current := getattr(_waiting, "pass_", None):
        current[1](f"Gemini {current[0]} ({model}): HTTP 200 after {time.monotonic() - began:.0f} s", "info")
    try:
        parts = reply["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    except (KeyError, IndexError, TypeError):
        raise GeminiError("Gemini returned no usable answer") from None


LANGUAGES = {"km": "natural spoken Cambodian Khmer", "en": "natural spoken English"}
STYLES = {"cinematic": "professional movie dubbing", "modern": "modern everyday conversation",
          "historical": "historical Chinese drama", "romance": "romantic drama", "family": "family drama",
          "comedy": "comedy", "action": "action film", "formal": "respectful, formal speech"}
EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "excited", "surprised", "serious", "whisper", "warm")
def instruction(target: str, style: str) -> str:
    text = (f"You are a screenplay translator and dubbing director. Translate Mandarin film dialogue into "
            f"{LANGUAGES[target]} for {STYLES.get(style, STYLES['cinematic'])}, as a voice actor would perform it. "
            "Translate meaning and intention, not word order. The Mandarin comes from speech recognition and can "
            "contain a wrong word or pronoun: go by what the scene shows was meant. Keep names, numbers, negations and questions. "
            "Use the same name for a character and the same terms everywhere. Each line has a time budget: "
            "when a natural line would not fit, say it shorter without losing essential meaning. "
            "Work out from the whole scene who is speaking to whom and how they are related. For each line also give "
            "the emotion the actor should perform. Before answering, check every line against its Mandarin and its "
            "seconds, and correct wrong, missing, repeated or too long wording. Add nothing. Return one item per "
            "requested id and no others.")
    if target == "km":
        text += (" Choose pronouns and politeness from how the speakers are related in the story, not from "
                 "their sex alone. Drop an obvious subject, avoid stiff written forms, and use particles only "
                 "where a native speaker would.")
    return text + "\n\n" + FORMAT


FORMAT = ("Lines arrive as `id|speaker|start_ms|end_ms|chinese` in scene order; `# speakers:` gives each label's "
          "sex, and other lines starting with # are notes or earlier context that you never return. Read the whole "
          "conversation first, then reply with nothing but one line per id: `id|final_speaker|emotion|cont|khmer`.\n"
          "final_speaker: the given label, unless it is clearly impossible (one label asking and answering itself, "
          "two people arguing under one label, a loudspeaker announcement or a child under an adult's label). Then "
          "name a second person in S2 as S2A (then S2B), an announcement ANNOUNCER, a child CHILD, and keep one "
          "label for one person throughout.\n"
          "emotion: neutral, angry, excited or warm.\n"
          "cont: 1 if the next line is the same speaker finishing this same sentence, else 0.\n"
          "khmer: natural spoken dialogue that can be said within end_ms minus start_ms, edited as a whole scene so "
          "replies follow each other, with no speaker codes and no Latin letters.")


def _field(text: str) -> str:
    return " ".join(str(text).replace("|", " ").split())


def outcome(error: Exception) -> str:
    status = getattr(error, "status", None)
    return f"HTTP {status}" if status else "no HTTP status (timed out or no connection)"


def ask_any(instruction: str, prompt: str, model: str | None = None, tries: int = 2,
            last_resort: tuple[str, ...] = ()) -> str:
    """`generate`, with one more try on the next model while Google is busy or silent."""
    if model:
        names = [model]
    else:
        offered = models()
        names = ranked_models(offered) + [name for name in last_resort if name in offered]
    current = getattr(_waiting, "pass_", None)
    failed, last = 0, None
    for name in names:
        if name in exhausted:
            if current:
                current[1](f"Gemini {current[0]}: {name} skipped, {exhausted[name]} earlier in this run", "info")
            continue
        try:
            return generate(name, instruction, prompt)
        except GeminiError as error:
            last = error
            if name in exhausted:  # quota or billing: the next model costs no waiting
                continue
            if not isinstance(error, Unavailable):
                raise
            failed += 1
            if failed >= tries:
                raise
    raise last or Unavailable("Every Gemini model has used up its quota", status=429)


def speaker_label(line: dict) -> str:
    return _field(line.get("speaker") or "S1")


def speaker_code(line: dict) -> str:
    """S5 heard as a woman -> F5. A renamed character keeps its name."""
    gender = {"male": "M", "female": "F"}.get(line.get("gender"), "")
    name = str(line.get("speaker") or "S1")
    if found := re.fullmatch(r"(?:S|SPEAKER_)(\d+)", name):
        return f"{gender or 'S'}{int(found[1])}"
    return _field(f"{gender}:{name}" if gender else name)


def compact(lines: list[dict], *, glossary: dict | None = None, characters: str | None = None,
            context: list[dict] | None = None) -> str:
    """The whole request as text: one line per subtitle, far fewer tokens than JSON."""
    head = [f"# characters: {_field(characters)}"] if characters else []
    head += [f"# term: {_field(k)} = {_field(v)}" for k, v in (glossary or {}).items()
             if any(k in line["zh"] for line in lines)]
    head += [f"# {speaker_label(c)}|{_field(c['zh'])}" + (f"|{_field(c['km'])}" if c.get("km") else "")
             for c in context or []]
    sexes = {speaker_label(line): line.get("gender") for line in lines}
    if known := ", ".join(f"{label} {sex}" for label, sex in sexes.items() if sex in ("male", "female")):
        head.append(f"# speakers: {known}")

    def row(line: dict) -> str:
        return (f"{line['id']}|{speaker_label(line)}|{line.get('start_ms', 0)}|{line.get('end_ms', 0)}|"
                f"{_field(line['zh'])}")

    return "\n".join(head + [row(line) for line in lines])


_KHMER = re.compile(r"[\u1780-\u17ff]")
_ECHOED_CODE = re.compile(r"^(?:SPEAKER_?|[MFS])\d+\s*[:\-]?\s+(?=.*[\u1780-\u17ff])")


def merge_compact_translation(reply: str, expected) -> dict:
    """Match the `id|khmer` lines of a reply to the ids that were asked for.

    Code fences, blank lines and remarks are ignored; only the first `|` separates the id. Returns the matched
    texts and what did not match: missing, duplicate (the first one wins) and unknown ids."""
    wanted = list(expected)
    matched, emotions, duplicate, unknown = {}, {}, [], []
    speakers, continues = {}, {}
    for line in reply.splitlines():
        head, separator, text = line.strip().strip("`").partition("|")
        head = head.strip(" \t>*-|")
        if not separator or not head.isdigit():
            continue
        identifier, text = int(head), text.strip().strip("|`").strip()
        # Gemini sometimes echoes the input (`id|F1|2.5|khmer`) or adds `|angry`: none of that may be spoken.
        fields = [field.strip() for field in text.split("|")]
        label = None
        if len(fields) >= 4 and fields[1].lower() in EMOTIONS and fields[2] in ("0", "1"):
            label, mood, carries = fields[0], fields[1].lower(), fields[2] == "1"
            fields = fields[3:]
        while len(fields) > 1 and not _KHMER.search(fields[0]):
            fields.pop(0)
        text = _ECHOED_CODE.sub("", "|".join(fields))
        rest, separator, last = text.rpartition("|")
        emotion = last.strip().lower() if separator and last.strip().lower() in EMOTIONS else None
        text = " ".join((rest if emotion else text).replace("|", " ").split())
        if identifier not in wanted:
            unknown.append(identifier)
        elif identifier in matched:
            duplicate.append(identifier)
        elif text:
            if label is not None:
                speakers[identifier], emotion, continues[identifier] = label, mood, carries
            matched[identifier] = text
            if emotion:
                emotions[identifier] = emotion
    return {"matched": matched, "emotions": emotions, "speakers": speakers, "continues": continues, "expected": len(wanted),
            "missing": [i for i in wanted if i not in matched], "duplicate": duplicate, "unknown": unknown}


def describe_characters(samples: dict[str, dict], model: str | None = None) -> dict[str, tuple[str, str]]:
    """{speaker: (gender, age)} judged from what each one says. Text only.

    `samples` is {speaker: {"pitch": Hz or None, "lines": [Mandarin]}}."""
    prompt = "\n".join(f"{name}|{info.get('pitch') or '?'} Hz|{' / '.join(map(_field, info['lines']))}"
                       for name, info in samples.items())
    reply = ask_any(
                     "Each line is `speaker|median pitch|some of what that film character says` in Mandarin. Judge "
                     "who speaks from how they are addressed, kinship words and what they talk about, with the pitch "
                     "as a hint. Reply only `speaker|male or female|child, young, adult or older`, one per line.", prompt, model)
    found = {}
    for line in reply.splitlines():
        parts = [part.strip(" `*").lower() for part in line.split("|")]
        if len(parts) == 3 and parts[1] in ("male", "female") and parts[2] in ("child", "young", "adult", "older"):
            if name := next((n for n in samples if n.lower() == parts[0]), None):
                found[name] = (parts[1], parts[2])
    return found


POLISH = ("You are the Khmer dubbing script editor. Each line is `id|speaker|seconds|chinese|draft khmer`, in scene "
          "order. Read the whole conversation first, then rewrite the drafts so they sound like real Cambodians "
          "talking: natural word order, everyday particles, replies that follow from what was just said, one "
          "consistent name, pronoun and level of politeness for each character and pair of characters. Fix wrong "
          "meaning and names that were left half translated. Keep every line speakable within its seconds; never "
          "add information, merge or split lines. Return every id, unchanged lines too, as `id|khmer` and nothing "
          "else.")


def polish(lines: list[dict], *, model: str | None = None, characters: str | None = None) -> dict[int, str]:
    """A second pass over the whole script: {id: smoother Khmer}. `lines` are compact lines with their `km`.

    Ids the editor did not return keep their draft."""
    head = f"# characters: {_field(characters)}\n" if characters else ""
    prompt = head + "\n".join(f"{line['id']}|{speaker_code(line)}|{line.get('seconds', 0):g}|{_field(line['zh'])}|"
                              f"{_field(line['km'])}" for line in lines)
    reply = ask_any(POLISH, prompt, model)
    matched = merge_compact_translation(reply, [line["id"] for line in lines])["matched"]
    return {i: text for i, text in matched.items() if _KHMER.search(text) and not re.search(r"[\u4e00-\u9fff]", text)}


FIT = ("You shorten Khmer film dubbing that does not fit its time. Each line is "
       "`id|speaker|seconds allowed|seconds spoken|chinese|khmer`. Rewrite the Khmer as natural colloquial speech "
       "with fewer syllables (at least one to three fewer, more when far over), same meaning, same names and "
       "politeness. Never drop a negation, question or number. Return `id|khmer` only.")


def fit(lines: list[dict], *, model: str | None = None) -> dict[int, str]:
    """{id: shorter Khmer} for lines too long to be spoken in their time."""
    prompt = "\n".join(f"{line['id']}|{speaker_code(line)}|{line['seconds']:g}|{line['spoken']:g}|"
                       f"{_field(line['zh'])}|{_field(line['km'])}" for line in lines)
    reply = ask_any(FIT, prompt, model, last_resort=SHORT_PASS_MODELS)
    matched = merge_compact_translation(reply, [line["id"] for line in lines])["matched"]
    return {i: t for i, t in matched.items() if _KHMER.search(t) and not re.search(r"[A-Za-z\u4e00-\u9fff]", t)}


def translate(lines: list[dict], *, target: str = "km", style: str = "cinematic",
              glossary: dict[str, str] | None = None, characters: str | None = None,
              context: list[dict] | None = None, model: str | None = None,
              emotions: dict[int, str] | None = None) -> dict[int, str]:
    """{id: translation} for lines of {id, zh, speaker, seconds}. Lines Gemini leaves out are asked once more.
    `emotions`, when given, is filled with {id: emotion}.

    Successful batches are cached, so a resumed job does not pay for them again.
    """
    model = model or choose_model(models())
    cache = config.DATA / "cache" / "gemini"

    def ask(wanted: list[dict], task: str) -> dict[int, str]:
        prompt = f"# {task}\n" + compact(wanted, glossary=glossary, characters=characters, context=context)
        digest = hashlib.sha256(f"{model}\n{instruction(target, style)}\n{prompt}".encode()).hexdigest()
        stored = cache / f"{digest}.json"
        if stored.is_file():
            answer = json.loads(stored.read_text(encoding="utf-8"))
        else:
            ids = [line["id"] for line in wanted]
            merged = merge_compact_translation(generate(model, instruction(target, style), prompt), ids)
            answer = [{"id": i, "text": text, "emotion": merged["emotions"].get(i),
                       "speaker": merged["speakers"].get(i), "cont": merged["continues"].get(i)}
                      for i, text in merged["matched"].items()]
            if not merged["missing"]:
                cache.mkdir(parents=True, exist_ok=True)
                stored.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        if emotions is not None:
            emotions.update({item["id"]: item["emotion"] for item in answer if item.get("emotion") in EMOTIONS})
            # who speaks and whether the sentence carries on travel in the same mapping, under pair keys
            emotions.update({("speaker", item["id"]): (item["speaker"], item.get("cont"))
                             for item in answer if item.get("speaker")})
        return {item["id"]: item["text"] for item in answer}

    done = ask(lines, "Translate every line.")
    missing = [line for line in lines if line["id"] not in done]
    if missing:
        done |= ask(missing, "These lines were left out. Translate every one.")
    return done
