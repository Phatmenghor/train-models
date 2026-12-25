import json
import os
import tempfile
import zipfile

os.environ.setdefault("SHADOW_DATA", tempfile.mkdtemp(prefix="shadow-test-"))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from shadow import config, jobs
from shadow.datasets import catalog, importers, store, versions
from shadow.datasets import jobs as dataset_jobs  # noqa: F401  registers handlers

ZH = ["你今天要去哪里？", "我明天回家看妈妈。", "他已经离开这个城市了。", "请把门关上好吗？", "我们没有时间了。"]
KM = ["ថ្ងៃនេះអ្នកទៅណា?", "ថ្ងៃស្អែកខ្ញុំទៅផ្ទះជួបម៉ាក់។", "គាត់បានចាកចេញពីទីក្រុងនេះហើយ។",
      "សូមបិទទ្វារបានទេ?", "យើងអស់ពេលហើយ។"]


def write(name: str, text: str) -> str:
    path = config.INPUTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return f"inputs/{name}"


def run(job_type: str, **params) -> dict:
    job = jobs.run_job(jobs.create(job_type, params)["id"])
    assert job["status"] == "completed", job["error"]
    return job["result"]


def corpus(name: str) -> str:
    rows = [{"zh": z, "km": k, "source": f"film{i % 4}", "license": "test-only"}
            for i, (z, k) in enumerate(zip(ZH, KM))]
    rows += [rows[0], {"zh": "没有翻译的句子。", "km": "", "source": "film1", "license": "test-only"},
             {"zh": "hello", "km": "hello", "source": "film2", "license": ""}]
    write(f"{name}.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    run("dataset_import", dataset=name, path=f"inputs/{name}.jsonl")
    return name


def test_import_validate_review_version_export():
    name = corpus("films")
    result = run("dataset_validate", dataset=name)
    assert result["validated"] == 8 and result["exact_duplicates"] == 1
    assert {"missing_km", "missing_license", "not_chinese", "not_khmer"} <= set(result["issues"])
    assert store.search(name, issue="missing_km")["total"] == 1
    assert store.search(name, q="妈妈")["total"] == 1
    page = store.search(name, limit=3, offset=6)
    assert page["total"] == 8 and len(page["items"]) == 2

    manifest = versions.create_version(name)
    assert manifest["version"] == "v1" and sum(manifest["counts"].values()) == 5
    assert manifest["excluded"] == {"status": 0, "duplicate": 1, "errors": 2}
    split_sources = [set(v) for v in manifest["sources"].values()]
    assert not (split_sources[0] & split_sources[1] or split_sources[0] & split_sources[2]
                or split_sources[1] & split_sources[2])
    assert all(manifest["counts"].values())

    first = store.search(name)["items"][0]
    fixed = store.review(first["id"], "dara", km="ថ្ងៃនេះអ្នកនឹងទៅណា?")
    assert fixed["status"] == "corrected" and fixed["original"]["km"] == KM[0]
    store.review(first["id"], "dara", status="rejected")
    assert versions.create_version(name)["version"] == "v2"
    assert versions.verify(name, "v1")["ok"]

    assert versions.export(name, "v1", "csv").read_text(encoding="utf-8").startswith("split,zh,km")
    with zipfile.ZipFile(versions.export(name, "v1")) as bundle:
        assert "manifest.json" in bundle.namelist()
    with (versions.version_dir(name, "v1") / "train.jsonl").open("a") as handle:
        handle.write("tampered\n")
    assert not versions.verify(name, "v1")["ok"]
    with pytest.raises(RuntimeError):
        versions.export(name, "v1")


def test_require_review_and_unvalidated():
    name = corpus("unreviewed")
    with pytest.raises(RuntimeError):
        versions.create_version(name)
    run("dataset_validate", dataset=name)
    with pytest.raises(ValueError):
        versions.create_version(name, require_review=True)


def test_near_duplicate_and_clean():
    lines = [{"zh": "我们明天早上八点在学校门口见面吧", "km": "ព្រឹកស្អែកម៉ោងប្រាំបីយើងជួបគ្នានៅមាត់ទ្វារសាលា"},
             {"zh": "我们明天早上八点在学校门口见面啊", "km": "ព្រឹកស្អែកម៉ោងប្រាំបីយើងជួបគ្នានៅមាត់ទ្វារសាលាណា"},
             {"zh": "這個問題很難", "km": "បញ្ហា​នេះ  ពិបាកណាស់"}]
    write("near.json", json.dumps(lines, ensure_ascii=False))
    run("dataset_import", dataset="near", path="inputs/near.json", license="test-only", source="s")
    result = run("dataset_clean", dataset="near")
    assert result["near_duplicates"] == 1 and result["normalized"] == 3
    third = store.search("near")["items"][2]
    assert third["zh"] == "这个问题很难。" and "​" not in third["km"] and third["original"]["zh"] == "這個問題很難"


def test_import_formats_and_subtitle_pairing():
    write("a.csv", 'zh,km,source,license\n你好,សួស្តី,m,cc0\n')
    write("a.tsv", "你好\tសួស្តី\n")
    assert run("dataset_import", dataset="fmt", path="inputs/a.csv")["imported"] == 1
    assert run("dataset_import", dataset="fmt", path="inputs/a.tsv", columns=["zh", "km"])["imported"] == 1
    write("z.srt", "1\n00:00:01,000 --> 00:00:03,000\n你好\n\n2\n00:00:05,000 --> 00:00:08,000\n再见\n\n"
                   "3\n00:00:20,000 --> 00:00:22,000\n没有对应\n")
    write("k.srt", "1\n00:00:01,200 --> 00:00:03,100\nសួស្តី\n\n2\n00:00:05,000 --> 00:00:06,500\nលា\n\n"
                   "3\n00:00:06,500 --> 00:00:08,000\nសិនហើយ\n\n4\n00:01:00,000 --> 00:01:02,000\nផ្សេង\n")
    pairs = importers.pair_subtitles(config.INPUTS / "z.srt", config.INPUTS / "k.srt")
    assert pairs == [{"zh": "你好", "km": "សួស្តី"}, {"zh": "再见", "km": "លា សិនហើយ"}]
    assert run("dataset_import", dataset="fmt", path="inputs/z.srt", km_path="inputs/k.srt")["imported"] == 2
    with zipfile.ZipFile(config.INPUTS / "m.zip", "w") as bundle:
        bundle.writestr("c.km-zh.zh_CN", "你好\n再见\n")
        bundle.writestr("c.km-zh.km", "សួស្តី\nលាហើយ\n")
    assert run("dataset_import", dataset="fmt", path="inputs/m.zip")["imported"] == 2
    write("bad.km", "សួស្តី\n")
    job = jobs.run_job(jobs.create("dataset_import", {"dataset": "fmt", "path": "inputs/z.srt",
                                                      "km_path": "../../secret.srt"})["id"])
    assert job["status"] == "failed" and "outside" in job["error"]


def test_parquet_import():
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet

    pyarrow.parquet.write_table(pyarrow.table({"zh": ["你好"], "km": ["សួស្តី"]}), config.INPUTS / "p.parquet")
    assert run("dataset_import", dataset="pq", path="inputs/p.parquet", license="cc0")["imported"] == 1


def test_import_retry_does_not_duplicate(monkeypatch):
    monkeypatch.setattr(importers, "BATCH", 2)
    write("r.jsonl", "\n".join(json.dumps({"zh": "你好", "km": "សួស្តី", "license": "x"}) for _ in range(5)))
    original, calls = importers._insert, []

    def flaky(*args):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        original(*args)

    monkeypatch.setattr(importers, "_insert", flaky)
    job = jobs.run_job(jobs.create("dataset_import", {"dataset": "retry", "path": "inputs/r.jsonl"})["id"])
    assert job["status"] == "failed"
    jobs.retry(job["id"])
    assert jobs.run_job(job["id"])["status"] == "completed"
    assert store.search("retry")["total"] == 5


def test_voice_dataset():
    folder = config.INPUTS / "voice"
    folder.mkdir(parents=True, exist_ok=True)
    rate = 22_050
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(rate * 2) / rate)).astype("float32")
    quiet = np.zeros(rate // 2, dtype="float32")
    for index, speaker in enumerate(("a", "b", "c")):
        sf.write(folder / f"{speaker}.wav", np.concatenate([quiet, tone * (1 - index * 0.1), quiet]), rate)
    (folder / "broken.wav").write_bytes(b"not audio")
    meta = [{"audio": f"{s}.wav", "text": KM[i], "speaker": s, "consent": "signed-form-1", "license": "test-only",
             "source": f"session-{s}"} for i, s in enumerate("abc")]
    meta += [{"audio": "broken.wav", "text": KM[3], "speaker": "d", "license": "test-only", "source": "x"}]
    (folder / "metadata.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in meta), "utf-8")
    run("dataset_import", dataset="voices", kind="voice", path="inputs/voice")
    result = run("dataset_validate", dataset="voices")
    assert result["issues"] == {"missing_consent": 1, "audio_unreadable": 1}
    manifest = versions.create_version("voices")
    root = versions.version_dir("voices", "v1")
    lines = [json.loads(line) for split in versions.SPLITS
             for line in (root / f"{split}.jsonl").read_text("utf-8").splitlines()]
    assert len(lines) == 3 and all((root / line["audio"]).is_file() and line["consent"] for line in lines)
    assert all(manifest["counts"].values()) and versions.verify("voices", "v1")["ok"]


def test_split_keeps_speakers_together():
    items = [{"source": s, "speaker": p, "audio": "x"} for s, p in
             [("s1", "a"), ("s2", "a"), ("s3", "b"), ("s4", "c"), ("s5", "d")]]
    splits = versions.split_groups(items)
    where = {(i["source"], i["speaker"]): name for name, group in splits.items() for i in group}
    assert where["s1", "a"] == where["s2", "a"]


def test_download_checksum(monkeypatch):
    monkeypatch.setattr(catalog, "sources", lambda: {"t": {
        "license": "cc0", "license_verified": True, "url": "https://example.org",
        "files": [{"name": "f.txt", "url": "https://example.org/f.txt", "sha256": "0" * 64}]}})
    monkeypatch.setattr(catalog.registry, "_fetch_url", lambda url, target, progress: target.write_text("x"))
    with pytest.raises(RuntimeError, match="Checksum"):
        catalog.download("t")
    with pytest.raises(KeyError):
        catalog.download("nope")


def test_api():
    from shadow.api import app

    client = TestClient(app)
    corpus("apiset")
    run("dataset_validate", dataset="apiset")
    assert any(s["id"] == "ntrex128-zh-km" for s in client.get("/datasets/sources").json())
    assert client.get("/datasets/apiset/records", params={"limit": 2}).json()["total"] == 8
    assert client.get("/datasets/apiset/stats").json()["records"] == 8
    assert client.get("/datasets/nothing/stats").status_code == 404
    record = client.get("/datasets/apiset/records").json()["items"][1]
    reply = client.patch(f"/datasets/records/{record['id']}", json={"reviewer": "r", "status": "approved"})
    assert reply.json()["status"] == "approved"
    assert client.post("/datasets/apiset/versions", json={}).status_code == 201
    assert client.post("/datasets/apiset/versions/v1/export", params={"format": "jsonl"}).status_code == 200
    assert client.get("/datasets/apiset/versions/..%2F..%2Fx/verify").status_code in (400, 404)
