import subprocess

from shadow import contact_sheets, gemini, speaker_check, voice_cast

KHMER = "\u1787\u17c6\u179a\u17b6\u1794"


def test_the_six_field_reply_gives_age_and_sex_and_the_old_format_still_reads():
    reply = f"1|S1|older_woman|warm|0|{KHMER}\n2|CHILD|child_girl|excited|1|{KHMER}\n3|S2|angry|0|{KHMER}\n4|S2|-|calm|0|{KHMER}"
    merged = gemini.merge_compact_translation(reply, [1, 2, 3, 4])
    assert merged["archetypes"] == {1: "older_woman", 2: "child_girl"}
    assert merged["speakers"] == {1: "S1", 2: "CHILD", 3: "S2", 4: "S2"} and set(merged["matched"].values()) == {KHMER}


def test_each_age_and_sex_has_its_own_voice_and_older_ones_are_never_bright():
    made = {key: voice_cast.description({"role": role, "gender": speaker_check.ROLES[role][0]}, 1)
            for key, role in gemini.ARCHETYPES.items()}
    assert len(set(made.values())) == len(made)
    assert "sixties" in made["older_woman"] and "soprano" not in made["older_woman"]
    assert made["adult_man"].startswith("An adult man") and "girl" in made["child_girl"]


def test_a_line_keeps_the_age_seen_for_it():
    segment = {"id": 1, "speaker": "S1"}
    speaker_check.take(segment, "S1", False, "adult_man")
    assert segment["gender_age"] == "adult_man"


def test_frames_become_numbered_sheets_of_twenty(tmp_path):
    video = tmp_path / "film.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=3",
                    str(video)], check=True)
    frame = contact_sheets.grab(video, 1.0, tmp_path / "frames" / "1.jpg")
    assert frame and contact_sheets.grab(video, 60.0, tmp_path / "frames" / "late.jpg") is None
    sheets = contact_sheets.sheets([(number, frame) for number in range(1, 22)])
    assert len(sheets) == 2 and all(sheet.startswith(b"\xff\xd8") for sheet in sheets)


def test_pictures_are_attached_to_the_request(monkeypatch):
    sent = []
    monkeypatch.setattr(gemini, "call", lambda path, body: sent.append(body) or
                        {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    gemini.generate("gemini-4-helium", "rules", "lines", [b"\xff\xd8x"])
    assert [list(part) for part in sent[0]["contents"][0]["parts"]] == [["text"], ["inlineData"]]
    assert "gender_age" in gemini.instruction("km", "cinematic", True)
    assert "gender_age" not in gemini.instruction("km", "cinematic")
