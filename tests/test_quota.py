import datetime as dt

import pytest

from shadow import config, gemini, quota

KEY = "test-key"
MODELS = ["gemini-4-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-carbon", "gemma-4-31b-it"]


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    quota.remember_models(KEY, MODELS)


def test_free_tier_total_is_what_is_left_of_the_finite_pools():
    found = quota.summary(KEY)
    assert [row["model"] for row in found["rows"]] == [
        "gemini-4-carbon", "gemini-4-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
    assert found["tier"] == "free" and found["total"] == 100 and found["rows"][0]["status"] == "PAID ONLY"
    quota.answered(KEY, "gemini-4-helium")
    rows = {row["model"]: row for row in quota.summary(KEY)["rows"]}
    assert rows["gemini-4-helium"]["used"] == 1 and rows["gemini-4-helium"]["percent"] == 95


def test_a_daily_429_empties_a_model_and_lowers_the_total():
    quota.limited(KEY, "gemini-3.5-flash-lite", "RPD", 0)
    found = quota.summary(KEY)
    assert found["total"] == round(100 * 40 / 540) and quota.badge(found)[1] == "amber"
    quota.limited(KEY, "gemini-4-helium", "RPM", 30)
    assert {r["model"]: r["status"] for r in quota.summary(KEY)["rows"]}["gemini-4-helium"] == "COOLDOWN"
    for model in ("gemini-4-helium", "gemini-3.8-flash"):
        quota.limited(KEY, model, "RPD", 0)
    assert quota.badge(quota.summary(KEY)) == ("Total: 0%", "coral")


def test_an_unlimited_tier_1_model_makes_the_total_unlimited_and_402_makes_it_zero():
    quota.set_tier("tier1")
    assert quota.badge(quota.summary(KEY)) == ("Total: ∞", "mint")
    quota.refused(KEY, "gemini-4-carbon", 402)
    found = quota.summary(KEY)
    assert found["total"] == 0 and quota.badge(found) == ("Total: 0% · 402", "coral")
    assert {row["status"] for row in found["rows"]} == {"402 PREPAY"}
    quota.answered(KEY, "gemini-4-carbon")
    assert quota.summary(KEY)["status"] == ""


def test_counts_restart_on_the_next_pacific_day(monkeypatch):
    quota.answered(KEY, "gemini-4-helium")
    tomorrow = (dt.date.fromisoformat(quota.today()) + dt.timedelta(days=1)).isoformat()
    monkeypatch.setattr(quota, "today", lambda: tomorrow)
    assert quota.summary(KEY)["total"] == 100
    assert gemini.model_class("gemini-2.5-flash-lite") == "old"
