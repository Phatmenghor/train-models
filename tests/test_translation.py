"""The film translation engine and the Gemini Web bridge, with no network."""
import json
import threading

import pytest

from shadow import config, gemini, pipeline, translation, web_bridge

KHMER = "សួស្តី"


class Recorder(threading.Event):
    """A stop event that remembers how long it was asked to wait, without waiting."""

    def __init__(self):
        super().__init__()
        self.waits = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return False


def film(count):
    return [{"id": i, "start": i * 2.0, "end": i * 2.0 + 1.5, "zh": f"台词{i}", "speaker": "S1"}
            for i in range(1, count + 1)]


def test_517_lines_split_into_40_with_three_read_only_context_lines():
    segments = film(517)
    groups = translation.batches(segments, 40)
    assert [len(group) for group in groups] == [40] * 12 + [37]
    before = translation.context(segments, groups[1][0], lambda s: s["speaker"])
    assert [line["zh"] for line in before] == ["台词38", "台词39", "台词40"]
    assert all(line["do_not_retranslate"] for line in before)
    assert [len(group) for group in translation.batches(segments, translation.settings({})[0])] == [200, 200, 117]
    assert translation.settings({"translate_batch": 5, "translate_workers": 9}) == (20, 4)


def test_request_is_one_compact_line_per_subtitle():
    lines = [{"id": 1, "zh": "你到底|想干什么？", "speaker": "S2", "gender": "male"},
             {"id": 2, "zh": "别吵了。", "speaker": "妈妈", "gender": "female", "seconds": 1.5}]
    assert gemini.compact(lines) == "1|M2|你到底 想干什么？\n2|F:妈妈|1.5|别吵了。"
    assert gemini.merge_compact_translation(f"2|1.5|{KHMER}", [2])["matched"] == {2: KHMER}
    reply = f"Sure:\n```\n1|{KHMER}|angry\n2|{KHMER}\n```"
    merged = gemini.merge_compact_translation(reply, [1, 2])
    assert merged["matched"] == {1: KHMER, 2: KHMER} and merged["emotions"] == {1: "angry"}


@pytest.mark.parametrize("status", [503, 429])
def test_busy_server_is_retried_with_growing_jittered_waits_then_the_next_model(status):
    stop, asked, said = Recorder(), [], []

    def request(model):
        asked.append(model)
        if model == "first":
            raise gemini.Unavailable(gemini.describe(status), 0.0, status)
        return "ok"

    assert translation.with_retry(request, ["first", "second"], stop=stop, report=said.append) == ("ok", 1)
    assert asked == ["first"] * 4 + ["second"]
    assert all(base <= wait <= base * 1.5 for base, wait in zip((5, 12, 25), stop.waits))
    assert any("Retry 1/3" in line for line in said)


def test_rejected_key_and_daily_quota_are_not_retried():
    stop, asked = Recorder(), []

    def denied(model):
        asked.append(model)
        raise gemini.Unavailable(gemini.describe(403), None, 403)

    with pytest.raises(gemini.Unavailable, match="403"):
        translation.with_retry(denied, ["first", "second"], stop=stop, report=lambda _: None)
    assert asked == ["first"] and not stop.waits

    def daily(model):
        asked.append(model)
        if model == "first":
            raise gemini.Unavailable(gemini.describe(429, "RPD"), 30.0, 429, "RPD")
        return "ok"

    assert translation.with_retry(daily, ["first", "second"], stop=stop, report=lambda _: None)[0] == "ok"
    assert not stop.waits


class Context:
    job_id = "translation-test"

    def __init__(self, directory):
        self.directory = directory
        self.messages = []

    def check(self):
        pass

    def progress(self, fraction, stage, message=""):
        self.messages.append(message)

    def log(self, *args):
        pass


def job(directory, **params):
    run = pipeline.Run(Context(directory), {"input": "inputs/film.mp4", "translate_batch": 20, **params})
    if not run.path("segments.json").exists():
        run.save_segments(film(50))
    return run


@pytest.fixture
def fake_gemini(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(translation, "BACKOFF_SECONDS", ())
    monkeypatch.setattr(translation, "STAGGER_SECONDS", 0.01)
    monkeypatch.setattr(gemini, "configured", lambda: True)
    monkeypatch.setattr(gemini, "models", lambda: ["gemini-3.6-flash"])
    asked, broken = [], set()

    def translate(lines, **options):
        asked.append(lines[0]["id"])
        if lines[0]["id"] in broken:
            raise gemini.Unavailable(gemini.describe(503), 0.0, 503)
        return {line["id"]: KHMER for line in lines}

    monkeypatch.setattr(gemini, "translate", translate)
    return asked, broken


def test_resume_translates_only_the_batches_that_are_missing(tmp_path, fake_gemini):
    asked, broken = fake_gemini
    broken.add(41)
    run = job(tmp_path, translate_workers=1)
    with pytest.raises(pipeline.jobs.JobBlocked, match="2/3 batches are saved"):
        pipeline.translate(run)
    assert sorted(p.name for p in (tmp_path / "translation_cache").iterdir()) == ["batch_001.json", "batch_002.json"]
    broken.clear()
    asked.clear()
    run = job(tmp_path)
    run.save_segments([{k: v for k, v in s.items() if k != "km"} for s in run.segments()])  # the cache alone
    pipeline.translate(run)
    assert asked == [41] and all(s["km"] == KHMER for s in run.segments())
    assert any(m.startswith("batch 3/3") for m in run.context.messages)


def test_web_bridge_finishes_what_the_api_could_not(tmp_path, fake_gemini):
    asked, broken = fake_gemini
    run = job(tmp_path, translate_mode="web")
    with pytest.raises(pipeline.jobs.JobBlocked, match="Waiting for Gemini Web: 50 lines"):
        pipeline.translate(run)
    assert not asked
    prompts = web_bridge.export(tmp_path, run.params)
    assert len(prompts) == 3 and "\n1|S1|1.9|台词1\n" in prompts[0] and "\n1|S1|1.9|台词1\n" not in prompts[1]

    reply = "```\n" + "\n".join(f"{i}|{KHMER}|happy" for i in range(1, 20)) + "\n20|还是中文|calm\n99|x|calm\n```"
    report = web_bridge.import_reply(tmp_path, run.params, reply)
    assert report["imported"] == 19 and report["unknown"] == [99] and list(report["rejected"]) == [20]
    assert report["missing"] == [] and report["untranslated"] == 31
    rest = json.dumps([{"id": i, "text": KHMER} for i in range(20, 50)])  # a JSON answer is understood too
    report = web_bridge.import_reply(tmp_path, run.params, f"```json\n{rest}\n```")
    assert report["missing"] == [50] and report["untranslated"] == 1
    web_bridge.import_reply(tmp_path, run.params, f"50|{KHMER}|calm")
    pipeline.translate(job(tmp_path, translate_mode="web"))  # nothing left, so the job carries straight on
    assert not asked and run.segments()[0]["provider"] == "gemini-web"
    assert run.segments()[0]["emotion"] == "happy"


def test_merger_splits_on_the_first_bar_and_reports_what_did_not_match():
    reply = f"```text\n\n1|{KHMER}|{KHMER}\n2|{KHMER}\n2|{KHMER}{KHMER}\n\nDone!\n7|{KHMER}\n```"
    merged = gemini.merge_compact_translation(reply, [1, 2, 3])
    assert merged["matched"] == {1: f"{KHMER} {KHMER}", 2: KHMER} and merged["expected"] == 3
    assert (merged["missing"], merged["duplicate"], merged["unknown"]) == ([3], [2], [7])


@pytest.mark.parametrize("short", [False, True])
def test_one_request_that_fails_or_comes_back_short_is_split_in_two(tmp_path, fake_gemini, monkeypatch, short):
    sizes = []

    def translate(lines, **options):
        sizes.append(len(lines))
        if len(lines) == 50 and not short:
            raise gemini.Unavailable(gemini.describe(503), 0.0, 503)
        kept = lines[:10] if len(lines) == 50 else lines
        return {line["id"]: KHMER for line in kept}

    monkeypatch.setattr(gemini, "translate", translate)
    run = job(tmp_path, translate_batch=600)
    pipeline.translate(run)
    assert sizes == ([50, 20, 20] if short else [50, 25, 25])
    assert all(s["km"] == KHMER for s in run.segments())


def test_times_from_silence_free_audio_return_to_the_original():
    from shadow.components import asr

    speech = [{"start": 16_000, "end": 48_000}, {"start": 160_000, "end": 192_000}]  # 1-3 s and 10-12 s
    segments = [{"start": 0.5, "end": 1.5, "words": []}, {"start": 2.0, "end": 3.5, "words": []}]
    asr.restore_times(segments, speech)
    assert [(s["start"], s["end"]) for s in segments] == [(1.5, 2.5), (10.0, 11.5)]


def test_an_echoed_speaker_code_or_time_limit_is_never_part_of_the_line():
    reply = f"1|F1|{KHMER}\n2|M12|2.5|{KHMER}|sad\n3|F:妈妈|{KHMER}\n4|F2 {KHMER}"
    assert gemini.merge_compact_translation(reply, [1, 2, 3, 4])["matched"] == {i: KHMER for i in range(1, 5)}


def test_the_polishing_pass_edits_drafts_and_never_blocks_the_job(tmp_path, fake_gemini, monkeypatch):
    better = "ជម្រាបសួរ"
    monkeypatch.setattr(gemini, "polish", lambda lines, **_: {lines[0]["id"]: better})
    run = job(tmp_path, translate_batch=600)
    pipeline.translate(run)
    first, second = run.segments()[:2]
    assert (first["km"], first["km_draft"], second["km"]) == (better, KHMER, KHMER)

    def busy(lines, **_):
        raise gemini.Unavailable(gemini.describe(503), 0.0, 503)

    monkeypatch.setattr(gemini, "polish", busy)
    run.save_segments(film(50))
    pipeline.translate(job(tmp_path, translate_batch=600))
    assert all(s["km"] for s in run.segments())


def test_speaker_check_splits_one_label_joins_cut_sentences_and_ignores_bad_labels():
    from shadow import speaker_check

    lines = [{"id": i, "speaker": "S2", "start": i * 2.0, "end": i * 2.0 + 1.9, "zh": "好。", "km": "ល្អ។"}
             for i in range(1, 4)]
    reply = "1|S2|woman|angry|join\n2|S2|woman|neutral|-\n3|CHILD_1|girl|excited|-\n3|rm -rf|girl|warm|-"
    answers = speaker_check.parse(reply, {1, 2, 3})
    roles, changed = speaker_check.apply(lines, answers)
    assert roles == {"S2": "woman", "CHILD_1": "girl"} and changed == 1
    joined, count = speaker_check.join_sentences(lines)
    assert count == 1 and [s["speaker"] for s in joined] == ["S2", "CHILD_1"]
    assert joined[0]["end"] == lines[1]["end"] and joined[0]["emotion"] == "angry"


def test_a_silent_model_is_left_at_once_and_two_of_them_end_the_wait():
    import threading

    from shadow import translation

    asked, notes = [], []

    def silent(model):
        asked.append(model)
        raise gemini.Unavailable("Gemini is unavailable: no answer from Gemini")

    with pytest.raises(gemini.Unavailable):
        translation.with_retry(silent, ["a", "b", "c"], stop=threading.Event(), report=notes.append)
    assert asked == ["a", "b"] and "timed out" in notes[-1]


def test_an_optional_pass_waits_less_tries_twice_and_logs_the_status(monkeypatch):
    logged = []

    def busy(path, body=None, **_):
        raise gemini.Unavailable("busy", status=503)

    monkeypatch.setattr(gemini, "call", busy)
    monkeypatch.setattr(gemini, "models", lambda: [])
    monkeypatch.setattr(gemini, "ranked_models", lambda _: ["a", "b", "c"])
    with gemini.optional("polish", lambda message, level: logged.append(message)), pytest.raises(gemini.Unavailable):
        gemini.ask_any("rules", "text")
    assert len(logged) == 2 and "polish (a): HTTP 503 after" in logged[0]
