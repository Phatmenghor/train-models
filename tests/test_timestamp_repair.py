from shadow.components.asr import merge_degenerate_repeats, move_displaced_words
from shadow.pipeline import keep_corrections


def word(text, start, end, probability=0.9):
    return {"word": text, "start": start, "end": end, "probability": probability}


def line(text, *words):
    return {"zh": text, "start": words[0]["start"], "end": words[-1]["end"], "words": list(words), "flags": []}


def test_leading_word_in_silence_moves_next_to_its_line():
    source = line("那戴围巾", word("那", 215.77, 216.05, 0.03), word("戴", 237.4, 237.64), word("围巾", 237.64, 238.06))
    fixed = move_displaced_words(source, [(237.3, 238.1)])
    assert 237.0 < fixed["start"] < 237.4
    assert fixed["words"][0]["end"] == 237.4
    assert fixed["timing_repaired_from"] == 215.77


def test_leading_word_that_was_really_spoken_stays():
    source = line("好，走吧", word("好", 10.0, 10.5), word("走", 13.0, 13.3), word("吧", 13.3, 13.5))
    assert move_displaced_words(source, [(9.9, 10.6), (12.9, 13.6)]) == source


def test_two_displaced_leading_words_move_together():
    source = line("少爷您", word("少", 1.0, 1.3), word("爷", 1.3, 1.6), word("您", 6.0, 6.3))
    fixed = move_displaced_words(source, [(5.8, 6.4)])
    assert fixed["start"] > 5.0
    assert [w["end"] <= n["start"] + 1e-6 for w, n in zip(fixed["words"], fixed["words"][1:])] == [True, True]


def test_degenerate_repeat_is_folded_into_previous_line():
    real = line("老黄。", word("老", 885.11, 885.57, 0.6), word("黄", 885.63, 886.89))
    ghost = line("老黄。", word("老", 886.89, 887.07, 0.01), word("黄", 887.07, 887.07))
    merged = merge_degenerate_repeats([real, ghost], [(886.5, 887.11)])
    assert len(merged) == 1
    assert merged[0]["end"] == 887.07 and merged[0]["merged_repeats"] == 1


def test_confident_repeat_is_kept():
    first = line("李延！", word("李", 1.0, 1.3), word("延", 1.3, 1.6))
    second = line("李延！", word("李", 1.7, 2.0), word("延", 2.0, 2.3))
    assert len(merge_degenerate_repeats([first, second], [(1.0, 2.3)])) == 2


def test_manual_correction_survives_a_much_shorter_retimed_line():
    old = [{"start": 215.77, "end": 239.08, "zh": "a", "km": "fixed", "km_manual": True}]
    new = [{"start": 237.12, "end": 239.08, "zh": "a", "km": "machine"}]
    assert keep_corrections(new, old)[0]["km"] == "fixed"


def test_subtitle_credit_is_recognised_but_dialogue_about_subtitles_is_not():
    from shadow.text.chinese import is_subtitle_credit

    assert is_subtitle_credit("字幕by索兰娅。")
    assert is_subtitle_credit("字幕由 Amara.org 社区提供")
    assert not is_subtitle_credit("字幕太小了，我看不清。")
    assert not is_subtitle_credit("字幕组什么时候能交稿？")


def test_chinese_leakage_is_retried_without_surrounding_dialogue(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from shadow import pipeline as p

    contexts = []

    class Translator:
        supports_context = True

        def translate(self, texts, *, context, **options):
            contexts.append(context)
            return ["有客人。" if len(contexts) < 3 else "មានភ្ញៀវ។"]

    job = SimpleNamespace(directory=tmp_path, check=lambda: None, progress=lambda *a: None)
    run = p.Run(job, {"input": "inputs/film.mp4"})
    run.component = lambda kind: nullcontext(Translator())
    run.save_segments([{"id": 1, "start": 0, "end": 1, "zh": "有客人。"},
                       {"id": 2, "start": 1.5, "end": 2, "zh": "再见", "km": "លាហើយ"}])
    assert p.translate(run) == {"translated": 1, "flagged": 0}
    assert len(contexts) == 3 and contexts[-1] == []
    assert run.segments()[0]["km"] == "មានភ្ញៀវ។"


def test_correction_follows_the_matching_text_not_the_longest_overlap():
    old = [{"start": 0, "end": 10, "zh": "走吧", "km": "ទៅ", "km_manual": True}]
    new = [{"start": 1, "end": 3, "zh": "你好", "km": "a"}, {"start": 9, "end": 10, "zh": "走吧", "km": "b"}]
    assert [s["km"] for s in keep_corrections(new, old)] == ["a", "ទៅ"]


def test_voiced_leading_word_is_not_dragged_along():
    source = line("好走吧", word("好", 1.0, 1.2), word("走", 1.2, 1.7), word("吧", 4.0, 4.3))
    assert move_displaced_words(source, [(0.9, 1.2), (3.9, 4.4)]) == source


def test_full_length_repeat_with_one_bad_alignment_is_kept():
    first = line("老黄", word("老黄", 1.0, 1.5))
    second = line("老黄", word("老", 1.65, 1.65, 0.01), word("黄", 1.65, 2.2))
    assert len(merge_degenerate_repeats([first, second], [(1.6, 2.2)])) == 2


def test_repetition_sign_is_spoken_not_sent_to_the_voice():
    from shadow.text.khmer import verbalize

    assert verbalize("ជួសជុលបន្តិចម្តងៗបានតើ") == "ជួសជុលបន្តិចម្តងម្តងបានតើ"
    assert verbalize("ថ្ងៃៗ") == "ថ្ងៃថ្ងៃ"
    assert "ៗ" not in verbalize("ៗ គ្នា ៗ")
