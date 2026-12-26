"""Duration and storage projections from what a run on this machine actually measured.

    python -m shadow.training.estimate <run name or folder> [--config full.yaml]

Nothing is assumed about hardware speed: without measured steps there is no estimate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from shadow import config
from shadow.training import data
from shadow.training.config import TrainConfig, load_config

# Changing one of these changes what a step costs, so the measurement would not carry over.
MUST_MATCH = ("task", "method", "base_model", "student_model", "student_layers", "optimizer",
              "gradient_accumulation", "gradient_checkpointing")
MAY_DIFFER = ("precision", "max_source_length", "max_target_length")


def _bytes(path: Path) -> int:
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size if path.is_file() else 0


def _entries(run: Path) -> list[dict]:
    metrics = run / "metrics.jsonl"
    if not metrics.is_file():
        raise ValueError(f"{run.name} has no measurements yet (no metrics.jsonl)")
    return data.read_jsonl(metrics)


def estimate_run(run: Path, target: TrainConfig | None = None) -> dict:
    """Project `target` (default: the run's own config, all epochs) from the measurements in `run`."""
    history = _entries(run)
    steps = [h for h in history if h["type"] == "train" and "seconds" in h]
    # The first step of every session includes one-off setup (allocator, CUDA kernels).
    warm = [h["seconds"] for h in steps if h.get("session_step") != 1]
    if len(warm) < 2:
        raise ValueError(f"{run.name} has too few timed steps; run at least 3")
    measured = load_config(run / "config.json")
    locked = json.loads((run / "locked.json").read_text(encoding="utf-8"))
    batch_size = locked["resolved_batch_size"]
    warnings = []
    if target is None:
        target = measured.model_copy(update={"max_steps": None})
    else:
        different = [k for k in MUST_MATCH if getattr(target, k) != getattr(measured, k)]
        if target.batch_size not in ("auto", batch_size):
            different.append("batch_size")
        if different:
            raise ValueError(f"The measurement does not apply: {', '.join(different)} differ. Do a short run "
                             "with the target's settings.")
        warnings = [f"{k} differs from the measured run" for k in MAY_DIFFER
                    if getattr(target, k) != getattr(measured, k)]

    dataset = data.dataset_dir(target.dataset)
    examples = len(data.read_jsonl(dataset / "train.jsonl"))
    if target.method == "distill_sequence" and target.mix_gold:
        examples *= 2
    validation = min(target.eval_samples, len(data.read_jsonl(dataset / "validation.jsonl")))
    per_epoch = math.ceil(math.ceil(examples / batch_size) / target.gradient_accumulation)
    total = target.max_steps or per_epoch * target.epochs
    step_seconds = median(warm)

    evaluations = [h for h in history if h["type"] == "eval" and h.get("seconds") and h.get("samples")]
    per_sample = median(h["seconds"] / h["samples"] for h in evaluations) if evaluations else None
    count = 1 + (total // target.eval_steps if target.eval_steps else math.ceil(total / per_epoch))
    evaluation_hours = per_sample * validation * count / 3600 if per_sample is not None else None

    checkpoints = sorted((run / "checkpoints").glob("step-*.pt"))
    checkpoint = _bytes(checkpoints[-1]) if checkpoints else 0
    best = _bytes(run / "best.pt")
    exported = sum(_bytes(run / name) for name in ("model", "ct2", "ct2_base"))
    megabytes = lambda value: round(value / 2**20, 1)
    result = {
        "basis": f"median of {len(warm)} timed steps of run {run.name}", "seconds_per_step": round(step_seconds, 4),
        "batch_size": batch_size, "train_examples": examples, "steps_per_epoch": per_epoch, "total_steps": total,
        "training_hours": round(step_seconds * total / 3600, 3),
        "evaluation_hours": round(evaluation_hours, 3) if evaluation_hours is not None else None,
        "checkpoint_mb": megabytes(checkpoint), "best_mb": megabytes(best), "export_mb": megabytes(exported) or None,
        # One checkpoint more than kept exists while the next is being written.
        "peak_storage_mb": megabytes((target.keep_checkpoints + 1) * checkpoint + best + exported),
        "warnings": warnings,
        "note": "Projection from this machine's short run. Longer lines or clips than in that run make steps "
                "slower; early stopping can end sooner. Teacher translation and final conversion are not included.",
    }
    if not exported:
        result["warnings"] = warnings + ["The run exported no model, so peak_storage_mb excludes the export"]
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m shadow.training.estimate", description=__doc__)
    parser.add_argument("run", help="run name under data/checkpoints, or a run folder")
    parser.add_argument("--config", type=Path, help="the full run to project; default: the measured run's config")
    arguments = parser.parse_args(argv)
    folder = Path(arguments.run)
    folder = folder if (folder / "metrics.jsonl").is_file() else config.CHECKPOINTS / arguments.run
    target = load_config(arguments.config) if arguments.config else None
    print(json.dumps(estimate_run(folder, target), indent=2))


if __name__ == "__main__":
    main()
