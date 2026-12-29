"""The app's own count of Gemini requests per model and day, and what that leaves.

Google does not report a remaining balance, so every figure here is an estimate: requests this app saw
answered, against daily limits written below. Use of the same key elsewhere is not seen. Counts restart at
midnight Pacific time, as Google's daily quotas do."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from zoneinfo import ZoneInfo

from shadow import config

TIERS = ("auto", "free", "tier1")
UNLIMITED = None
# requests per day for each model class (see gemini.model_class); 0 means the tier does not offer it
LIMITS = {
    "free": {"top": 0, "flagship": 20, "flash": 20, "pro": 0, "lite": 500, "old": 20, "gemma": 14_400},
    "tier1": {"top": UNLIMITED, "flagship": 10_000, "flash": 10_000, "pro": 250, "lite": 150_000,
              "old": UNLIMITED, "gemma": 14_400},
}


def today() -> str:
    return dt.datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()


def fingerprint(key: str) -> str:
    """Tells keys apart without storing any of them."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def _path():
    return config.DATA / "cache" / "gemini" / "quota.json"


def _load() -> dict:
    try:
        state = json.loads(_path().read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(state: dict) -> None:
    """A counter must never stop a film: a disk problem only loses the count."""
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        partial.write_text(json.dumps(state), encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        pass


def _entry(state: dict, key_id: str) -> dict:
    entry = state.setdefault("keys", {}).setdefault(key_id, {})
    if entry.get("day") != today():
        keep = {name: entry[name] for name in ("models", "blocked", "paid") if name in entry}
        entry.clear()
        entry.update(keep, day=today())
    return entry


def _change(key: str, apply) -> None:
    state = _load()
    apply(_entry(state, fingerprint(key)))
    _save(state)


def remember_models(key: str, names: list[str]) -> None:
    _change(key, lambda entry: entry.update(models=list(names)))


def answered(key: str, model: str) -> None:
    from shadow import gemini

    def apply(entry):
        used = entry.setdefault("used", {})
        used[model] = used.get(model, 0) + 1
        entry["active"] = model
        entry.pop("prepay", None)
        entry.get("blocked", {}).pop(model, None)
        if gemini.model_class(model) in ("top", "pro"):  # only a paid key is answered by these
            entry["paid"] = True
    _change(key, apply)


def limited(key: str, model: str, kind: str, wait: float) -> None:
    """A 429: the day's quota empties the model, a per-minute limit only rests it."""
    def apply(entry):
        if kind == "RPD":
            entry.setdefault("empty", {})[model] = True
        else:
            entry.setdefault("cooling", {})[model] = time.time() + (wait or 60.0)
    _change(key, apply)


def refused(key: str, model: str, status: int) -> None:
    def apply(entry):
        if status == 402:
            entry["prepay"] = True
        elif status in (403, 404) and model:
            entry.setdefault("blocked", {})[model] = status
    _change(key, apply)


def chosen_tier() -> str:
    tier = _load().get("tier")
    return tier if tier in TIERS else "auto"


def set_tier(tier: str) -> None:
    state = _load()
    state["tier"] = tier if tier in TIERS else "auto"
    _save(state)


def summary(key: str) -> dict:
    """{"total": percent or None for unlimited, "status", "tier", "active", "rows"} for one key, big to small."""
    from shadow import gemini

    state = _load()
    entry = _entry(state, fingerprint(key))
    tier = chosen_tier()
    if tier == "auto":
        tier = "tier1" if entry.get("paid") else "free"
    names = entry.get("models", [])
    try:
        ordered = gemini.ranked_models(names) + gemini.short_pass_models(names)
    except gemini.GeminiError:
        ordered = []
    prepay = bool(entry.get("prepay"))
    rows, left, capacity, unlimited = [], 0, 0, False
    for name in ordered:
        kind = gemini.model_class(name)
        limit = LIMITS[tier][kind]
        used = entry.get("used", {}).get(name, 0)
        status = ("402 PREPAY" if prepay else "NO ACCESS" if name in entry.get("blocked", {})
                  else "PAID ONLY" if limit == 0 else "EXHAUSTED" if name in entry.get("empty", {})
                  else "COOLDOWN" if entry.get("cooling", {}).get(name, 0) > time.time() else "READY")
        if status in ("402 PREPAY", "EXHAUSTED", "PAID ONLY", "NO ACCESS"):
            percent = 0
        elif limit is UNLIMITED:
            percent = None
        else:
            percent = round(100 * max(0, limit - used) / limit)
            status = "EXHAUSTED" if used >= limit else status
        rows.append({"model": name, "status": status, "used": used, "limit": limit, "percent": percent})
        if kind == "gemma" or status in ("PAID ONLY", "NO ACCESS"):
            continue
        if limit is UNLIMITED:
            unlimited = unlimited or status in ("READY", "COOLDOWN")
        else:
            capacity += limit
            left += 0 if status in ("EXHAUSTED", "402 PREPAY") else max(0, limit - used)
    if prepay:
        total = 0
    elif unlimited:
        total = None
    else:
        total = round(100 * left / capacity) if capacity else 0
    return {"total": total, "status": "402 PREPAY" if prepay else "", "tier": tier,
            "active": entry.get("active", ""), "rows": rows}


def badge(found: dict) -> tuple[str, str]:
    """(card text, signal colour): green above 30 %, yellow from 1 to 30 %, red at nothing."""
    total = found["total"]
    if found["status"]:
        return "Total: 0% · 402", "coral"
    if total is None:
        return "Total: ∞", "mint"
    return f"Total: {total}%", "mint" if total > 30 else "amber" if total > 0 else "coral"
