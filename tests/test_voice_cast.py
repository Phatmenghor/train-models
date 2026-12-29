"""Character voice casting and the dialogue mix."""
import numpy as np
import soundfile as sf

from shadow import media, voice_cast

RATE = 48_000


def tone(seconds, level=0.1, hz=220):
    return (level * np.sin(2 * np.pi * hz * np.arange(int(seconds * RATE)) / RATE)).astype("float32")


def test_the_cleanest_single_speaker_span_is_chosen(tmp_path):
    voices = tone(20, 0.2)
    music = np.concatenate([tone(10, 0.15, 90), tone(10, 0.001, 90)])  # the second half is clean
    sf.write(tmp_path / "v.wav", voices, RATE)
    sf.write(tmp_path / "m.wav", music, RATE)
    lines = [{"start": s, "end": s + 4, "zh": "你好", "speaker": "S1"} for s in (1, 12)]
    lines.insert(1, {"start": 6, "end": 9, "zh": "不", "speaker": "S1", "overlapping_speech": True})
    found = voice_cast.best_reference(lines, "S1", tmp_path / "v.wav", tmp_path / "m.wav", tmp_path / "S1.wav")
    assert (found["start"], found["end"], found["text"]) == (12, 16, "你好") and (tmp_path / "S1.wav").is_file()
    assert voice_cast.best_reference(lines, "S2", tmp_path / "v.wav", tmp_path / "m.wav", tmp_path / "x.wav") is None


def test_characters_get_different_descriptions_and_alike_voices_are_reported():
    profiles = [{"gender": "female"} for _ in range(12)]
    assert len({voice_cast.description(p, i) for i, p in enumerate(profiles)}) == 12
    assert "little boy" in voice_cast.description({"preset": "boy"}, 0)
    assert "A woman narrator" in voice_cast.description({"preset": "narrator", "gender": "female"}, 0)
    same, other = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    alike = voice_cast.similar({"S1": 200.0, "S2": 202.0, "S3": 120.0}, {"S1": same, "S2": same, "S3": other})
    assert [item["speakers"] for item in alike] == [["S1", "S2"]]


def test_lines_are_levelled_faded_and_the_music_ducks_under_them(tmp_path):
    for name, level in (("quiet", 0.02), ("loud", 0.6)):
        sf.write(tmp_path / f"{name}.wav", tone(1.5, level), RATE)
    dialogue = media.place_clips(tmp_path / "d.wav", [(1.0, tmp_path / "quiet.wav"), (5.0, tmp_path / "loud.wav")],
                                 8.0, level=media.LINE_LOUDNESS)
    samples = sf.read(dialogue)[0]
    first, second = samples[int(1.2 * RATE):int(2.3 * RATE)], samples[int(5.2 * RATE):int(6.3 * RATE)]
    assert abs(20 * np.log10(np.std(first) / np.std(second))) < 0.5
    assert abs(samples[RATE]) < 0.001 and np.max(np.abs(samples)) <= 10 ** (-1.4 / 20)

    sf.write(tmp_path / "bed.wav", tone(8, 0.1, 500), RATE)
    ducked = sf.read(media.duck_under(tmp_path / "bed.wav", dialogue, tmp_path / "ducked.wav"))[0]
    level = lambda a: np.std(ducked[int(a * RATE):int((a + 0.3) * RATE)]) / (0.1 / np.sqrt(2))
    assert level(0.2) > 0.99 and -8 < 20 * np.log10(level(1.6)) < -6
    assert level(4.0) > 0.95  # swelled back in the pause
    mixed = sf.read(media.mix(dialogue, tmp_path / "bed.wav", tmp_path / "mix.wav", duck=False))[0]
    assert np.max(np.abs(mixed)) < 1.0


def test_over_split_and_tiny_speakers_are_merged_without_chaining_or_crossing_gender():
    def at(degrees):
        return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])

    voices = {"S1": at(0), "S2": at(20), "S3": at(75), "S4": at(5), "S5": at(70)}
    lines = {"S1": 40, "S2": 10, "S3": 30, "S4": 8, "S5": 1}
    merged = voice_cast.merge(voices, lines, {"S1": "female", "S2": "female", "S3": "female", "S4": "male"})
    assert merged == {"S2": "S1", "S5": "S3"}
