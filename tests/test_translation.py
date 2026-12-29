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
    assert gemini.compact(lines) == ("# speakers: S2 male, 妈妈 female\n1|S2|0|0|你到底 想干什么？\n2|妈妈|0|0|别吵了。")
    assert gemini.merge_compact_translation(f"2|1.5|{KHMER}", [2])["matched"] == {2: KHMER}
    reply = f"Sure:\n```\n1|{KHMER}|angry\n2|{KHMER}\n```"
    merged = gemini.merge_compact_translation(reply, [1, 2])
    assert merged["matched"] == {1: KHMER, 2: KHMER} and merged["emotions"] == {1: "angry"}


@pytest.mark.parametrize("status", [503, 500])
def test_busy_server_is_retried_once_with_a_jittered_wait_then_the_next_model(status):
    stop, asked, said = Recorder(), [], []

    def request(model):
        asked.append(model)
        if model == "first":
            raise gemini.Unavailable(gemini.describe(status), 0.0, status)
        return "ok"

    assert translation.with_retry(request, ["first", "second"], stop=stop, report=said.append) == ("ok", 1)
    assert asked == ["first"] * 2 + ["second"]
    assert len(stop.waits) == 1 and 5 <= stop.waits[0] <= 7.5
    assert any("Retry 1/1" in line for line in said)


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
    assert len(prompts) == 3 and "\n1|S1|2000|3950|台词1\n" in prompts[0] and "\n1|S1|2000|3950|台词1\n" not in prompts[1]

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
    run.params["translate_polish"] = True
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


def test_a_silent_model_is_left_at_once():
    import threading

    from shadow import translation

    asked, notes = [], []

    def silent(model):
        asked.append(model)
        raise gemini.Unavailable("Gemini is unavailable: no answer from Gemini")

    with pytest.raises(gemini.Unavailable):
        translation.with_retry(silent, ["a", "b", "c"], stop=threading.Event(), report=notes.append)
    assert asked == ["a", "b", "c"] and "timed out" in notes[0]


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


@pytest.mark.parametrize("status", [429, 402])
def test_a_quota_or_billing_refusal_moves_on_without_waiting_and_is_remembered(monkeypatch, status):
    import threading

    from shadow import translation

    asked, notes = [], []
    monkeypatch.setattr(translation, "pause", lambda *_: pytest.fail("a spent model must not be waited for"))

    def request(model):
        asked.append(model)
        if model == "a":
            raise gemini.Unavailable("refused", 3600.0, status)
        return "ok"

    for _ in range(2):
        assert translation.with_retry(request, ["a", "b"], stop=threading.Event(), report=notes.append)[0] == "ok"
    assert asked == ["a", "b", "b"] and gemini.exhausted["a"].startswith(f"HTTP {status}")
    assert any("a skipped" in note for note in notes)


def test_text_models_are_ranked_by_generation_then_tier_and_others_are_left_out():
    offered = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-carbon",
               "gemini-helium", "gemini-3.1-pro-preview", "gemini-3.1-flash-lite", "gemini-3-flash-preview",
               "gemini-3.8-flash-tts", "gemini-3.1-flash-image", "gemini-omni-flash-preview", "gemini-embedding-001",
               "gemini-flash-latest", "gemini-2.5-computer-use-preview", "gemma-4-31b-it"]
    assert gemini.ranked_models(offered) == [
        "gemini-4-carbon", "gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3-flash-preview",
        "gemini-3.1-pro-preview", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"]
    assert gemini.ranked_models(["gemini-4-flash", "gemini-5-argon"])[0] == "gemini-5-argon"  # a new name sorts itself
    assert gemini.short_pass_models(offered) == ["gemma-4-31b-it"]


def test_a_minute_limit_cools_a_model_a_daily_one_ends_it_and_a_forbidden_one_stays_out():
    minute = gemini.Unavailable("slow down", 30.0, 429, "RPM")
    day = gemini.Unavailable("done", 30.0, 429, "RPD")
    forbidden = gemini.GeminiError("no")
    forbidden.status = 403
    assert gemini.spent("a", minute) and gemini.spent("b", day) and gemini.spent("c", forbidden)
    assert not gemini.spent("d", gemini.Unavailable("busy", None, 503))
    assert "RPM limit" in gemini.unavailable_reason("a") and "daily" in gemini.unavailable_reason("b")
    gemini.cooling["a"] = (0.0, "over")
    assert not gemini.unavailable_reason("a")
    gemini.new_run()
    assert not gemini.unavailable_reason("b") and "403" in gemini.unavailable_reason("c")


def test_gemma_rescues_only_a_short_rewrite(monkeypatch):
    asked = []

    def generate(model, instruction, prompt):
        asked.append(model)
        if model.startswith("gemini"):
            raise gemini.Unavailable("quota", 60.0, 429)
        return f"1|{KHMER}"

    monkeypatch.setattr(gemini, "generate", generate)
    monkeypatch.setattr(gemini, "models", lambda: ["gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"])
    assert gemini.fit([{"id": 1, "zh": "好", "km": KHMER, "seconds": 1, "spoken": 2}]) == {1: KHMER}
    assert asked == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemma-4-31b-it"]


def test_an_optional_pass_gets_fifty_seconds(monkeypatch):
    seen = []

    def urlopen(request, timeout):
        seen.append(timeout)
        raise TimeoutError

    monkeypatch.setattr(gemini.urllib.request, "urlopen", urlopen)
    with gemini.optional("polish", lambda *_: None), pytest.raises(TimeoutError):
        gemini._http("k", "models")
    with pytest.raises(TimeoutError):
        gemini._http("k", "models")
    assert seen == [50, 180]


def test_one_reply_carries_speaker_emotion_continuation_and_khmer():
    reply = f"1|S2A|angry|1|{KHMER}\n2|ANNOUNCER|neutral|0|F1 {KHMER}\n3|{KHMER}"
    merged = gemini.merge_compact_translation(reply, [1, 2, 3])
    assert merged["matched"] == {1: KHMER, 2: KHMER, 3: KHMER}
    assert merged["speakers"] == {1: "S2A", 2: "ANNOUNCER"} and merged["emotions"] == {1: "angry", 2: "neutral"}
    assert merged["continues"] == {1: True, 2: False}


def test_a_pasted_web_reply_in_the_same_format_sets_speaker_and_emotion(tmp_path):
    from shadow import web_bridge

    pipeline.write_json(tmp_path / "segments.json",
                        [{"id": 1, "start": 0.0, "end": 2.0, "zh": "好。", "speaker": "S2"}])
    assert "1|S2|0|2000|好。" in web_bridge.export(tmp_path, {})[0]
    web_bridge.import_reply(tmp_path, {}, f"1|S2A|warm|0|{KHMER}")
    line = pipeline.read_json(tmp_path / "segments.json")[0]
    assert (line["speaker"], line["speaker_heard"], line["emotion"], line["km"]) == ("S2A", "S2", "warm", KHMER)


def test_after_two_silent_models_the_high_quota_ones_are_asked(monkeypatch):
    monkeypatch.setattr(translation, "BACKOFF_SECONDS", ())
    asked = []

    def request(model):
        asked.append(model)
        if model.endswith("lite"):
            return "ok"
        raise gemini.Unavailable("no answer from Gemini", None, None)

    models = ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    answer, _ = translation.with_retry(request, models, stop=threading.Event(), report=lambda _: None)
    assert answer == "ok" and asked == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def test_a_line_with_chinese_or_thai_letters_is_asked_again(monkeypatch, tmp_path):
    monkeypatch.setattr(gemini.config, "DATA", tmp_path)
    replies = iter(["1|សួស្តី员\n2|เชิญចូល", "1|សួស្តី\n2|เชิญចូល"])
    monkeypatch.setattr(gemini, "generate", lambda *a, **k: next(replies))
    lines = [{"id": i, "zh": "你好", "speaker": "S1", "seconds": 2} for i in (1, 2)]
    assert gemini.translate(lines, model="gemini-x") == {1: "សួស្តី", 2: "ចូល"}


def test_a_repeated_answer_after_the_emotion_fields_is_dropped():
    merged = gemini.merge_compact_translation("1|សួស្តី|neutral|0|សួស្តី", [1])
    assert merged["matched"][1] == "សួស្តី"


def test_the_last_try_of_a_short_pass_goes_to_a_high_quota_model(monkeypatch):
    names = ["gemini-4-helium", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    monkeypatch.setattr(gemini, "models", lambda: names)
    monkeypatch.setattr(gemini, "ranked_models", lambda offered: names)
    monkeypatch.setattr(gemini, "unavailable_reason", lambda name: None)
    asked = []

    def generate(name, *args):
        asked.append(name)
        if name.endswith("lite"):
            return "ok"
        raise gemini.Unavailable("no answer from Gemini")

    monkeypatch.setattr(gemini, "generate", generate)
    assert gemini.ask_any("rules", "prompt", tries=3) == "ok"
    assert asked == ["gemini-4-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_khmer_is_asked_for_as_everyday_speech_unless_the_style_is_formal():
    assert "Cambodians talk at home" in gemini.instruction("km", "cinematic")
    assert "Cambodians talk at home" not in gemini.instruction("km", "formal")
    assert "Cambodians talk at home" not in gemini.instruction("en", "cinematic")
