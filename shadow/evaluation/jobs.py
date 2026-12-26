"""Job "evaluate": compute automatic metrics and open a report that waits for human ratings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shadow import config, jobs, registry
from shadow.datasets import importers, versions
from shadow.evaluation import metrics, report, sheets, translation_checks

BROKEN = {"missing", "not_khmer", "untranslated_chinese"}


def _rows(path: str) -> list[dict]:
    return list(importers.rows(config.safe_path(path)))


def _speakers(path: str) -> list[dict]:
    """Reference/hypothesis turns from JSON, JSONL, CSV or RTTM."""
    target = config.safe_path(path)
    if target.suffix.lower() != ".rttm":
        return [r for r in importers.rows(target) if r.get("speaker") not in (None, "")]
    turns = []
    for line in target.read_text(encoding="utf-8").splitlines():
        part = line.split()
        if part and part[0] == "SPEAKER":
            turns.append({"start": float(part[3]), "end": float(part[3]) + float(part[4]), "speaker": part[7]})
    return turns


def _translate(context: jobs.JobContext, model_id: str, lines: list[str]) -> list[str]:
    """Real inference, checkpointed every batch so a retry continues where it stopped."""
    from shadow.components import create

    # The checkpoint belongs to one model revision and one input; anything else starts over.
    try:
        revision = registry.get(model_id)["revision"]
    except registry.ModelNotInstalled:
        revision = None
    key = hashlib.sha256(json.dumps([model_id, revision, lines], ensure_ascii=False).encode()).hexdigest()[:16]
    checkpoint: Path = context.directory / f"hypotheses-{key}.json"
    done = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    with create(model_id) as translator:
        while len(done) < len(lines):
            context.check()
            done += translator.translate(lines[len(done):len(done) + 8])
            checkpoint.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            context.progress(0.8 * len(done) / len(lines), "translate", f"{len(done)}/{len(lines)}")
    return done


def _translation(context: jobs.JobContext, model_id: str, rows: list[dict],
                 has_reference: bool) -> tuple[dict, list[str]]:
    """`has_reference`: rows are {zh, km (reference), hypothesis?}; otherwise km is the model output."""
    if not rows:
        raise ValueError("The translation input is empty")
    sources, generated = [str(r.get("zh", "")) for r in rows], False
    if not has_reference:
        outputs = [str(r.get("km", "")) for r in rows]
    elif all(r.get("hypothesis") is not None for r in rows):
        outputs = [str(r["hypothesis"]) for r in rows]
    else:
        outputs, generated = _translate(context, model_id, sources), True
    counts: dict[str, int] = {}
    broken = 0
    for row, source, output in zip(rows, sources, outputs):
        duration = row["end"] - row["start"] if not has_reference and "end" in row else None
        flags = translation_checks.check(source, output, duration)
        broken += bool(BROKEN & set(flags))
        for flag in flags:
            counts[flag] = counts.get(flag, 0) + 1
    result = {"lines": len(rows), "generated_by_model": generated, "flags": counts, "broken_line_share": round(broken / len(rows), 4),
              "repeated_neighbours": len(translation_checks.duplicate_neighbours(list(zip(sources, outputs))))}
    if has_reference:
        result.update(metrics.translation_metrics(outputs, [str(r.get("km", "")) for r in rows]))
    return result, outputs


def _segment_line(segment: dict, output: str, folder: Path) -> dict:
    """A movie job's segment with the path of its spoken Khmer clip, when there is one."""
    line = {"zh": segment.get("zh", ""), "km": output, "speaker": segment.get("speaker", ""),
            "start": segment.get("start", ""), "end": segment.get("end", "")}
    if clip := (segment.get("audio") or {}).get("file"):
        target = config.safe_path(folder / clip)
        if target.is_file():
            line["audio"] = target.relative_to(config.DATA).as_posix()
    movie = next((p for p in sorted(folder.glob("movie_khmer.m??"))), None)
    if movie:
        line["media"] = movie.relative_to(config.DATA).as_posix()
    return line


@jobs.handler("evaluate")
def evaluate_job(context: jobs.JobContext, params: dict) -> dict:
    """params: model_id, scope?, pass_mark?, and any of
    test_set (file) | dataset+version+split?  -> chrF/BLEU and rule checks
    segments (movie pipeline segments.json)   -> rule checks only
    asr (file with reference, hypothesis)     -> CER
    diarization {reference, hypothesis}       -> DER
    audio [files]                             -> level, clipping and noise figures
    """
    model_id = params.get("model_id", "")
    automatic: dict = {}
    context.progress(0.01, "evaluate", model_id)
    test_set = params.get("test_set")
    if params.get("dataset"):
        split = params.get("split", "test")
        if split not in versions.SPLITS:
            raise ValueError(f"split must be one of {versions.SPLITS}")
        folder = versions.version_dir(params["dataset"], params["version"])
        test_set = str(folder / f"{split}.jsonl")
    lines: list[dict] = []
    if test_set:
        rows = _rows(test_set)
        automatic["translation"], outputs = _translation(context, model_id, rows, True)
        lines = [{"zh": r.get("zh", ""), "reference": r.get("km", ""), "km": out, "speaker": r.get("speaker", "")}
                 for r, out in zip(rows, outputs)]
        # The approval gate refuses scores measured on training data.
        stem = config.safe_path(test_set).stem
        split = params.get("split", "test") if params.get("dataset") else stem
        if split in versions.SPLITS:
            automatic["translation"]["split"] = split
    elif params.get("segments"):
        rows = _rows(params["segments"])
        automatic["translation"], outputs = _translation(context, model_id, rows, False)
        folder = config.safe_path(params["segments"]).parent
        lines = [_segment_line(r, out, folder) for r, out in zip(rows, outputs)]
    context.check()
    if params.get("asr"):
        rows = _rows(params["asr"])
        automatic["asr"] = {"cer": metrics.character_error_rate([r["hypothesis"] for r in rows],
                                                                [r["reference"] for r in rows]),
                            "lines": len(rows)}
    if params.get("diarization"):
        pair = params["diarization"]
        automatic["diarization"] = metrics.diarization_error_rate(_speakers(pair["reference"]),
                                                                  _speakers(pair["hypothesis"]))
    if params.get("audio"):
        automatic["audio"] = {}
        for name in params["audio"]:
            context.check()
            automatic["audio"][name] = metrics.audio_metrics(config.safe_path(name))
    if not lines:
        lines = [{"audio": config.safe_path(n).relative_to(config.DATA).as_posix()} for n in params.get("audio", [])]
    result = report.create(model_id, automatic, params.get("scope", "movie"),
                           params.get("pass_mark", report.PASS_MARK))
    sheets.save_items(result["report_id"], lines)
    context.log(f"Report {result['report_id']} is waiting for human ratings of: {', '.join(result['incomplete'])}")
    return {"report_id": result["report_id"], "automatic": automatic, "incomplete": result["incomplete"],
            "path": (report.directory() / f"{result['report_id']}.json").relative_to(config.DATA).as_posix()}
