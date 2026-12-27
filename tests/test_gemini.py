import io
import json
import stat
import urllib.error

import pytest

from shadow import config, gemini

FIRST, SECOND = "A" * 30 + "1111", "B" * 30 + "2222"


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    return tmp_path


def fail(code, body=None):
    return urllib.error.HTTPError("https://x", code, "no", {}, io.BytesIO(json.dumps(body or {}).encode()))


def answer(items):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(items)}]}}],
            "usageMetadata": {"totalTokenCount": 7}}


def test_keys_are_stored_privately_and_never_shown(data):
    shown = gemini.add("Mine", FIRST)
    assert FIRST not in json.dumps([shown, gemini.accounts()]) and shown["key_hint"] == "…1111"
    assert stat.S_IMODE((data / "secrets" / "gemini_accounts.json").stat().st_mode) == 0o600
    with pytest.raises(ValueError):
        gemini.add("Again", FIRST)
    with pytest.raises(ValueError):
        gemini.add("Bad", "not a key")
    gemini.update(shown["id"], name="Work", enabled=False)
    assert gemini.accounts()[0]["state"] == "disabled" and not gemini.configured()
    gemini.remove(shown["id"])
    assert gemini.accounts() == []


def test_rate_limited_account_waits_and_another_answers(monkeypatch):
    gemini.add("one", FIRST, priority=1)
    gemini.add("two", SECOND, priority=2)
    used = []

    def http(key, path, body=None):
        used.append(key)
        if key == FIRST:
            raise fail(429, {"error": {"details": [{"retryDelay": "42s"}]}})
        return {"ok": True, "usageMetadata": {}}

    monkeypatch.setattr(gemini, "_http", http)
    assert gemini.call("models")["ok"]
    assert gemini.call("models")["ok"]
    assert used == [FIRST, SECOND, SECOND]  # the limited account is left alone until its time is up
    first = gemini.accounts()[0]
    assert first["state"] == "cooling" and 35 < first["cooldown_seconds"] <= 42


def test_all_accounts_limited_reports_when_to_resume(monkeypatch):
    gemini.add("one", FIRST)

    def http(*args):
        raise fail(429, {"error": {"details": [{"retryDelay": "30s"}]}})

    monkeypatch.setattr(gemini, "_http", http)
    with pytest.raises(gemini.Unavailable) as caught:
        gemini.call("models")
    assert 25 < caught.value.retry_after <= 30 and FIRST not in str(caught.value)


def test_rejected_key_is_set_aside_and_an_outage_is_not_retried(monkeypatch):
    gemini.add("one", FIRST, priority=1)
    gemini.add("two", SECOND, priority=2)
    outages = [fail(503)]

    def http(key, path, body=None):
        if key == FIRST:
            raise fail(403)
        if outages:
            raise outages.pop()
        return {"ok": True}

    monkeypatch.setattr(gemini, "_http", http)
    with pytest.raises(gemini.Unavailable, match="503"):
        gemini.call("models")  # one attempt per account: no repeating a request on its own
    assert [a["state"] for a in gemini.accounts()] == ["bad_key", "available"]
    assert gemini.call("models")["ok"]


def test_translation_asks_again_for_missing_lines_reviews_and_caches(monkeypatch):
    gemini.add("one", FIRST)
    prompts = []

    def http(key, path, body=None):
        payload = json.loads(body["contents"][0]["parts"][0]["text"])
        prompts.append(payload["task"])
        ids = [line["id"] for line in payload["lines"]]
        if len(prompts) == 1:
            ids = ids[:1]  # one line is left out at first
        return answer([{"id": i, "text": f"ខ្មែរ {i}"} for i in [*ids, 99]])

    monkeypatch.setattr(gemini, "_http", http)
    lines = [{"id": 1, "zh": "你好", "speaker": "A", "seconds": 1.5}, {"id": 2, "zh": "走吧", "speaker": "B", "seconds": 1}]
    result = gemini.translate(lines, model="gemini-test")
    assert result == {1: "ខ្មែរ 1", 2: "ខ្មែរ 2"}
    assert len(prompts) == 2 and prompts[1].startswith("These lines were left out")
    calls = len(prompts)
    gemini.translate(lines, model="gemini-test")
    assert len(prompts) == calls + 1  # only the incomplete first answer was not cached


def test_newest_plain_model_is_chosen(monkeypatch):
    monkeypatch.delenv("SHADOW_GEMINI_MODEL", raising=False)
    offered = ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3.8-flash", "gemini-4.0-flash-preview-tts"]
    assert gemini.choose_model(offered) == "gemini-3.8-flash"
    assert gemini.choose_model(offered[:1]) == "gemini-3.5-flash-lite"
    with pytest.raises(gemini.GeminiError):
        gemini.choose_model(["embedding-001"])


def test_local_translation_happens_only_when_the_job_allows_it(data, monkeypatch):
    from types import SimpleNamespace

    from shadow import pipeline as p

    gemini.add("one", FIRST)
    context = SimpleNamespace(directory=data, check=lambda: None, progress=lambda *a: None, log=lambda *a: None)
    run = p.Run(context, {"input": "inputs/film.mp4", "local_fallback": True})
    run.save_segments([{"id": 1, "start": 0, "end": 2, "zh": "你好"}, {"id": 2, "start": 3, "end": 5, "zh": "走吧"}])
    monkeypatch.setattr(gemini, "models", lambda: ["gemini-3.8-flash"])
    monkeypatch.setattr(gemini, "translate", lambda lines, **options: {1: "សួស្តី"})
    asked = []

    class Local:
        supports_context = False

        def translate(self, texts, **options):
            asked.extend(texts)
            return ["តោះ ទៅ" for _ in texts]

    run.component = lambda kind: __import__("contextlib").nullcontext(Local())
    assert p.translate(run)["translated"] == 2
    first, second = run.segments()
    assert (first["km"], first["translated_by"]) == ("សួស្តី", "gemini-3.8-flash")
    assert asked == ["走吧"] and first["provider"] == "gemini" and second["provider"] == "local"

    run.params = {"input": "inputs/film.mp4"}
    run.save_segments([{"id": 1, "start": 0, "end": 2, "zh": "你好"}, {"id": 2, "start": 3, "end": 5, "zh": "走吧"}])
    with pytest.raises(RuntimeError, match="resume the job"):
        p.translate(run)
    assert run.segments()[0]["km"] == "សួស្តី"  # finished lines survive for the retry


def test_a_job_without_a_gemini_account_stops_instead_of_translating_locally(data):
    from types import SimpleNamespace

    from shadow import pipeline as p

    context = SimpleNamespace(directory=data, check=lambda: None, progress=lambda *a: None, log=lambda *a: None)
    run = p.Run(context, {"input": "inputs/film.mp4"})
    run.save_segments([{"id": 1, "start": 0, "end": 2, "zh": "你好"}])
    run.component = lambda kind: pytest.fail("the local translator must not load")
    with pytest.raises(RuntimeError, match="No Gemini account"):
        p.translate(run)
    assert not run.segments()[0].get("km")


def test_a_blocked_job_is_paused_with_its_reason_and_can_resume(data, monkeypatch):
    from shadow import jobs

    def blocked(context, params):
        raise jobs.JobBlocked("No Gemini account is set up")

    monkeypatch.setattr(jobs, "load_handlers", lambda: {"blocked": blocked})
    job = jobs.run_job(jobs.create("blocked", {})["id"])
    assert (job["status"], job["error"]) == ("paused", "No Gemini account is set up")
    assert jobs.resume(job["id"])["status"] == "queued"


def test_a_busy_model_hands_over_to_the_next_and_the_line_records_it(data, monkeypatch):
    from types import SimpleNamespace

    from shadow import pipeline as p

    gemini.add("one", FIRST)
    logged = []
    context = SimpleNamespace(directory=data, check=lambda: None, progress=lambda *a: None,
                              log=lambda message, *a: logged.append(message))
    run = p.Run(context, {"input": "inputs/film.mp4"})
    run.save_segments([{"id": 1, "start": 0, "end": 2, "zh": "你好"}])
    monkeypatch.setattr(gemini, "models", lambda: ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"])

    def translate(lines, model, **options):
        if model == "gemini-3.8-flash":
            raise gemini.Unavailable("Gemini is unavailable: Gemini error HTTP 503", 0.0)
        return {1: "សួស្តី"}

    monkeypatch.setattr(gemini, "translate", translate)
    p.translate(run)
    assert run.segments()[0]["translated_by"] == "gemini-3.5-flash" and "Trying gemini-3.5-flash" in logged[0]


def test_a_used_up_model_does_not_block_the_account_for_other_models(data, monkeypatch):
    gemini.add("one", FIRST)

    def http(key, path, body=None):
        if "gemini-3.8-flash:" in path:
            raise fail(429)
        return {"ok": True}

    monkeypatch.setattr(gemini, "_http", http)
    with pytest.raises(gemini.Unavailable):
        gemini.call("models/gemini-3.8-flash:generateContent", {})
    assert gemini.call("models/gemini-3.5-flash:generateContent", {})["ok"]
    assert gemini.accounts()[0]["state"] == "available"
    with pytest.raises(gemini.Unavailable) as blocked:
        gemini.call("models/gemini-3.8-flash:generateContent", {})
    assert blocked.value.retry_after > 0


def test_account_routes_never_return_the_key(data):
    from fastapi.testclient import TestClient

    from shadow.api import app

    with TestClient(app) as client:
        made = client.post("/gemini/accounts", json={"name": "Mine", "key": FIRST})
        assert made.status_code == 200 and FIRST not in made.text
        for reply in (client.get("/gemini/accounts"), client.post("/gemini/accounts", json={"key": FIRST}),
                      client.post("/gemini/accounts", json={"key": "short key"}),
                      client.patch(f"/gemini/accounts/{made.json()['id']}", json={"key": "no good"})):
            assert FIRST not in reply.text and "no good" not in reply.text and "short key" not in reply.text
        assert client.delete(f"/gemini/accounts/{made.json()['id']}").status_code == 200


def test_a_mixing_change_does_not_repeat_separation(data):
    """Fingerprint tags belong to the stage whose output they change; separation is slow to repeat."""
    import inspect

    from shadow import pipeline as p

    source = inspect.getsource(p.fingerprint)
    separate = source[source.index('"separate": lambda'):source.index('"transcribe": lambda')]
    assert "steady-gain" not in separate and "steady-gain" in source[source.index('"mix": lambda'):]
