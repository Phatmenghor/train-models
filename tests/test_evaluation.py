import csv
import json
import os
import tempfile

os.environ.setdefault("SHADOW_DATA", tempfile.mkdtemp(prefix="shadow-test-"))

import pytest
from fastapi.testclient import TestClient

from shadow import config, jobs, registry
from shadow.evaluation import jobs as evaluation_jobs  # noqa: F401  registers the handler
from shadow.evaluation import metrics, report, sheets

KM = ["ថ្ងៃនេះអ្នកទៅណា?", "យើងអស់ពេលហើយ។"]


def test_translation_and_cer_metrics():
    same = metrics.translation_metrics(KM, KM)
    assert same["chrf"] == 100 and same["bleu_char"] == 100 and same["lines"] == 2
    assert metrics.translation_metrics(KM[::-1], KM)["chrf"] < 50
    assert metrics.character_error_rate(["我们走吧"], ["我们走吧。"]) == 0
    assert metrics.character_error_rate(["我们走了"], ["我们走吧"]) == 0.25
    with pytest.raises(ValueError):
        metrics.translation_metrics([], [])


def turns(*items):
    return [{"start": a, "end": b, "speaker": s} for a, b, s in items]


def test_der():
    ref = turns((0, 10, "A"), (10, 20, "B"))
    assert metrics.diarization_error_rate(ref, turns((0, 10, "x"), (10, 20, "y")))["der"] == 0
    merged = metrics.diarization_error_rate(ref, turns((0, 20, "x")))
    assert merged["der"] == 0.5 and merged["confusion_s"] == 10
    partial = metrics.diarization_error_rate(ref, turns((0, 10, "x"), (20, 25, "y")))
    assert partial["missed_s"] == 10 and partial["false_alarm_s"] == 5 and partial["der"] == 0.75
    assert metrics.diarization_error_rate(ref, [])["der"] == 1


def test_no_score_until_humans_finish():
    result = report.create("some-model", {})
    assert sum(report.WEIGHTS.values()) == 100
    assert result["final_score"] is None and not result["passed"] and not result["human_reviewed"]
    partial = {name: weight for name, weight in report.WEIGHTS.items() if name != "sync"}
    result = report.rate(result["report_id"], "sok", partial)
    assert result["incomplete"] == ["sync"] and result["final_score"] is None
    result = report.rate(result["report_id"], "sok", {"sync": 3})
    assert result["final_score"] == 98 and result["passed"] and result["human_reviewed"]
    result = report.rate(result["report_id"], "chan", {"sync": 1, "translation": 0})
    assert result["final_score"] == 87 and result["human"]["reviewers"] == ["chan", "sok"]
    for bad in ({"sync": 6}, {"nothing": 1}, {}):
        with pytest.raises(ValueError):
            report.rate(result["report_id"], "sok", bad)


def test_job_report_and_approval(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"test")
    registry.register_local("mt-eval-test", tmp_path, {"component": "translate"})
    config.INPUTS.mkdir(parents=True, exist_ok=True)
    rows = [{"zh": "你今天要去哪里？", "km": KM[0], "hypothesis": KM[0]},
            {"zh": "我们没有时间了。", "km": KM[1], "hypothesis": KM[1]}]
    (config.INPUTS / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    (config.INPUTS / "ref.rttm").write_text("SPEAKER f 1 0.0 2.0 <NA> <NA> A <NA> <NA>\n", "utf-8")
    (config.INPUTS / "hyp.json").write_text(json.dumps(turns((0, 2, "s1"))), "utf-8")
    job = jobs.run_job(jobs.create("evaluate", {
        "model_id": "mt-eval-test", "scope": "translation", "test_set": "inputs/eval.jsonl",
        "diarization": {"reference": "inputs/ref.rttm", "hypothesis": "inputs/hyp.json"}})["id"])
    assert job["status"] == "completed", job["error"]
    assert job["result"]["automatic"]["translation"]["chrf"] == 100
    assert job["result"]["automatic"]["diarization"]["der"] == 0

    from shadow.api import app

    client = TestClient(app)
    url = f"/evaluation/reports/{job['result']['report_id']}"
    assert client.post(f"{url}/approve").status_code == 400
    reply = client.post(f"{url}/ratings", json={"reviewer": "sok", "scores":
                                                {"translation": 18, "natural_khmer": 17, "context": 8}})
    # Good ratings do not rescue a score computed from translations typed into the test file.
    assert reply.json()["final_score"] == 86 and not reply.json()["passed"]
    assert "own output" in reply.json()["blockers"][0]
    assert client.post(f"{url}/approve").status_code == 400
    assert client.get("/evaluation/reports/none").status_code == 404


def test_approval_needs_model_output_and_can_be_withdrawn(tmp_path, monkeypatch):
    """The gate's logic only: the translation step is stubbed here, no model is involved."""
    from shadow.evaluation import jobs as evaluation_jobs

    (tmp_path / "weights.bin").write_bytes(b"gate")
    registry.register_local("mt-gate-test", tmp_path, {"component": "translate"})
    config.INPUTS.mkdir(parents=True, exist_ok=True)
    rows = [{"zh": "你今天要去哪里？", "km": KM[0]}, {"zh": "我们没有时间了。", "km": KM[1]}]
    (config.INPUTS / "gate.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    monkeypatch.setattr(evaluation_jobs, "_translate", lambda context, model, lines: [KM[0], KM[1]])
    job = jobs.run_job(jobs.create("evaluate", {"model_id": "mt-gate-test", "scope": "translation",
                                                "test_set": "inputs/gate.jsonl"})["id"])
    report_id = job["result"]["report_id"]
    good = {"translation": 18, "natural_khmer": 17, "context": 8}
    assert report.rate(report_id, "sok", good)["passed"]
    path = report.directory() / f"{report_id}.json"
    assert registry.approve("mt-gate-test", path)["approval"] == "approved"
    report.rate(report_id, "chan", {"translation": 0, "natural_khmer": 0, "context": 0})
    assert registry.get("mt-gate-test")["approval"] == "unapproved"


def test_broken_lines_block_passing():
    result = report.create("m", {"translation": {"broken_line_share": 0.5}}, "translation")
    result = report.rate(result["report_id"], "sok", {"translation": 20, "natural_khmer": 20, "context": 10})
    assert result["final_score"] == 100 and result["blockers"] and not result["passed"]


def test_cer_ignores_invisible_characters():
    assert metrics.character_error_rate([KM[0]], ["ថ្ងៃ​នេះ អ្នក​ទៅណា"]) == 0


def test_score_on_training_split_is_marked(tmp_path, monkeypatch):
    (tmp_path / "weights.bin").write_bytes(b"split")
    registry.register_local("mt-split-test", tmp_path, {"component": "translate"})
    config.INPUTS.mkdir(parents=True, exist_ok=True)
    (config.INPUTS / "train.jsonl").write_text(json.dumps({"zh": "你好", "km": KM[0]}, ensure_ascii=False), "utf-8")
    monkeypatch.setattr(evaluation_jobs, "_translate", lambda context, model, lines: [KM[0]])
    job = jobs.run_job(jobs.create("evaluate", {"model_id": "mt-split-test", "scope": "translation",
                                                "test_set": "inputs/train.jsonl"})["id"])
    result = report.rate(job["result"]["report_id"], "sok", {"translation": 20, "natural_khmer": 20, "context": 10})
    assert result["automatic"]["translation"]["split"] == "train" and not result["passed"]
    assert "training data" in result["blockers"][0]


def fill(path, values, overall=None):
    """Put scores into an exported sheet the way a reviewer would."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        source = (overall or {}) if row["item"] == "overall" else values
        for column in row:
            if column.split(" (")[0] in source:
                row[column] = source[column.split(" (")[0]]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_rating_sheet_round_trip():
    config.INPUTS.mkdir(parents=True, exist_ok=True)
    rows = [{"zh": "你今天要去哪里？", "km": KM[0], "hypothesis": KM[1]},
            {"zh": "=1+1", "km": KM[1], "hypothesis": KM[0]}]
    (config.INPUTS / "sheet.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    job = jobs.run_job(jobs.create("evaluate", {"model_id": "sheet-model", "scope": "translation",
                                                "test_set": "inputs/sheet.jsonl"})["id"])
    report_id = job["result"]["report_id"]
    path = sheets.export(report_id)
    good = {"translation": 16, "natural_khmer": 14, "context": 8}
    exported = fill(path, good)
    # The model's output is rated, the reference stays hidden, formulas are neutralised.
    assert [r["khmer"] for r in exported] == [KM[1], KM[0]] and "reference" not in exported[0]
    assert exported[1]["zh"] == "'=1+1"

    result = sheets.import_ratings(report_id, "sok", path)
    assert result["accepted"] == good and result["report"]["final_score"] == 76
    assert result["report"]["human"]["reviewers"] == ["sok"]

    blank = sheets.export(report_id)
    assert blank != path
    with pytest.raises(ValueError, match="no scores"):
        sheets.import_ratings(report_id, "chan", blank)
    partial = fill(blank, {})
    partial[0]["translation (0-20)"] = "10"
    with blank.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, list(partial[0]))
        writer.writeheader()
        writer.writerows(partial)
    result = sheets.import_ratings(report_id, "chan", blank)
    assert result["accepted"] == {} and result["partly_rated"] == {"translation": "1/2"}
    assert result["report"]["human"]["reviewers"] == ["sok"]
    fill(blank, {"translation": 21})
    with pytest.raises(ValueError, match="between"):
        sheets.import_ratings(report_id, "chan", blank)


def test_movie_sheet_has_clips_and_overall_row():
    folder = config.DATA / "jobs" / "movie-test"
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    (folder / "clips" / "00001.wav").write_bytes(b"RIFF")
    segment = {"id": 1, "zh": "你好", "km": KM[0], "speaker": "S1", "start": 1.0, "end": 2.0,
               "audio": {"file": "clips/00001.wav"}}
    (folder / "segments.json").write_text(json.dumps([segment], ensure_ascii=False), "utf-8")
    job = jobs.run_job(jobs.create("evaluate", {"model_id": "movie-model",
                                                "segments": "jobs/movie-test/segments.json"})["id"])
    assert job["status"] == "completed", job["error"]
    report_id = job["result"]["report_id"]

    from shadow.api import app

    client = TestClient(app)
    url = f"/evaluation/reports/{report_id}/sheet"
    path = config.DATA / client.post(url, json={}).json()["path"]
    lines = {n: w for n, w in report.WEIGHTS.items() if n not in sheets.WHOLE_FILE}
    rows = fill(path, lines, {"speaker_consistency": 5, "background": 4})
    assert rows[0]["audio"] == "jobs/movie-test/clips/00001.wav" and rows[-1]["item"] == "overall"
    reply = client.post(f"{url}/ratings", json={"reviewer": "sok", "path": str(path)}).json()
    assert reply["report"]["final_score"] == 99 and reply["report"]["human_reviewed"]
