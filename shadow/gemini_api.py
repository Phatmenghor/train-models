"""Gemini account management. Keys go in and never come back out."""
from __future__ import annotations

from fastapi import APIRouter, Body

from shadow import gemini

router = APIRouter()


@router.get("/gemini/accounts")
def list_accounts() -> list[dict]:
    return gemini.accounts()


# Bodies are read as plain dicts: the framework's validation errors would echo a mistyped key back.
@router.post("/gemini/accounts")
def add_account(body: dict = Body(...)) -> dict:
    return gemini.add(str(body.get("name") or ""), str(body.get("key") or ""),
                      _whole(body.get("priority", 1)), _whole(body.get("concurrency", 2)))


@router.patch("/gemini/accounts/{account_id}")
def edit_account(account_id: str, body: dict = Body(...)) -> dict:
    changes = {k: v for k, v in body.items() if v is not None}
    for field in ("priority", "concurrency"):
        if field in changes:
            changes[field] = _whole(changes[field])
    if "enabled" in changes and not isinstance(changes["enabled"], bool):
        raise ValueError("enabled must be true or false")
    for field in ("name", "key"):
        if field in changes:
            changes[field] = str(changes[field]).strip()
    return gemini.update(account_id, **changes)


@router.delete("/gemini/accounts/{account_id}")
def remove_account(account_id: str) -> dict:
    gemini.remove(account_id)
    return {}


@router.post("/gemini/accounts/{account_id}/test")
def test_account(account_id: str) -> dict:
    if account_id not in {a["id"] for a in gemini.accounts()}:
        raise KeyError(account_id)
    found = gemini.models(account_id)
    return {"ok": True, "models": found, "selected": gemini.choose_model(found)}


def _whole(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("Priority and concurrency must be whole numbers") from None
    if not 1 <= number <= 16:
        raise ValueError("Priority and concurrency must be between 1 and 16")
    return number
