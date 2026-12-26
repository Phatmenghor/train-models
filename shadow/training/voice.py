"""Khmer VITS (facebook/mms-tts-khm) fine-tuning.

transformers' VitsModel has no training loss, so this module does not train anything itself. It validates the
dataset, writes the input of the external recipe ylacombe/finetune-hf-vits (MIT), pinned to one commit, and
runs it as a subprocess. Set up the recipe with scripts/gpu/setup_vits_recipe.sh. The MMS weights are
CC BY-NC 4.0, and so is anything fine-tuned from them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from shadow import config, registry
from shadow.training import data
from shadow.training.config import TrainConfig, recommend_batch_size, resolve_precision

RECIPE_URL = "https://github.com/ylacombe/finetune-hf-vits"
RECIPE_COMMIT = "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"


def prepare_dataset(dataset: Path, destination: Path, speaker: str | None = None,
                    max_seconds: float = 20.0) -> dict:
    """Turn voice JSONL splits into an `audiofolder` dataset. Refuses clips without consent and license."""
    import soundfile

    splits = {name: data.read_jsonl(dataset / f"{name}.jsonl") for name in ("train", "validation")}
    speakers = sorted({r.get("speaker", "") for records in splits.values() for r in records})
    if speaker is None:
        if len(speakers) != 1:
            raise ValueError(f"The voice model has one speaker; choose `speaker` from {speakers}")
        speaker = speakers[0]
    # Copied clips are reused on resume, so refuse to continue if the dataset changed underneath.
    digest = hashlib.sha256(json.dumps([speaker, max_seconds, splits], sort_keys=True,
                                       ensure_ascii=False).encode()).hexdigest()
    marker = destination / "dataset.sha256"
    if marker.exists() and marker.read_text() != digest:
        raise ValueError("The dataset or speaker changed since this run started; use a new run name")
    destination.mkdir(parents=True, exist_ok=True)
    marker.write_text(digest)
    summary = {"speaker": speaker, "licenses": set(), "seconds": {}}
    for split, records in splits.items():
        folder = destination / split
        folder.mkdir(parents=True, exist_ok=True)
        rows, seconds = [], 0.0
        for number, record in enumerate(records, 1):
            if record.get("speaker", "") != speaker:
                continue
            for key in ("audio", "text", "consent", "license"):
                if not str(record.get(key, "")).strip():
                    raise ValueError(f"{split}.jsonl line {number}: {key!r} is required for voice training")
            source = config.safe_path(dataset / record["audio"], roots=(dataset,))
            duration = soundfile.info(str(source)).duration
            if not 1.0 <= duration <= max_seconds:
                continue
            name = f"{number:07d}{source.suffix.lower()}"
            if not (folder / name).exists():
                shutil.copyfile(source, folder / name)
            rows.append((name, record["text"]))
            seconds += duration
            summary["licenses"].add(record["license"])
        if not rows:
            raise ValueError(f"No usable {split} clips (1-{max_seconds:g} s) for speaker {speaker!r}")
        with (folder / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_name", "text"])
            writer.writerows(rows)
        summary[split] = len(rows)
        summary["seconds"][split] = round(seconds, 1)
    summary["licenses"] = sorted(summary["licenses"])
    return summary


def recipe_precision(cfg: TrainConfig) -> str:
    """The recipe only knows fp16 on or off. Off on CPU and on chips where fp16 yields NaN (GTX 16xx)."""
    if cfg.precision != "auto":
        return cfg.precision
    import torch

    if not torch.cuda.is_available():
        return "fp32"
    properties = torch.cuda.get_device_properties(0)
    resolved = resolve_precision("auto", "cuda", (properties.name, properties.major))
    return "fp32" if resolved == "fp32" else "fp16"


def recipe_config(cfg: TrainConfig, checkpoint: Path, dataset: Path, output: Path) -> dict:
    """Keys follow the recipe's training_config_examples/finetune_mms.json."""
    precision = recipe_precision(cfg)
    batch = (recommend_batch_size("full", task="voice", precision=precision)["batch_size"]
             if cfg.batch_size == "auto" else cfg.batch_size)
    values = {
        "project_name": cfg.name, "push_to_hub": False, "report_to": ["tensorboard"],
        "overwrite_output_dir": True, "output_dir": str(output),
        "dataset_name": str(dataset), "audio_column_name": "audio", "text_column_name": "text",
        "train_split_name": "train", "eval_split_name": "validation",
        "max_duration_in_seconds": cfg.max_clip_seconds, "min_duration_in_seconds": 1.0, "max_tokens_length": 500,
        "model_name_or_path": str(checkpoint), "preprocessing_num_workers": 2,
        "do_train": True, "do_eval": True, "num_train_epochs": cfg.epochs,
        "gradient_accumulation_steps": cfg.gradient_accumulation,
        "gradient_checkpointing": cfg.gradient_checkpointing, "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": batch, "learning_rate": cfg.learning_rate,
        "adam_beta1": 0.8, "adam_beta2": 0.99, "warmup_ratio": cfg.warmup_ratio, "group_by_length": False,
        "eval_steps": cfg.eval_steps or 50, "max_eval_samples": min(cfg.eval_samples, 25),
        "save_steps": cfg.save_steps, "save_total_limit": cfg.keep_checkpoints,
        "do_step_schedule_per_epoch": True, "weight_disc": 3, "weight_fmaps": 1, "weight_gen": 1,
        "weight_kl": 1.5, "weight_duration": 1, "weight_mel": 35, "fp16": precision == "fp16",
        "seed": cfg.seed,
    }
    if cfg.max_steps:
        values["max_steps"] = cfg.max_steps
    if any(output.glob("checkpoint-*")):
        values["resume_from_checkpoint"] = "latest"
    return values


def recipe_problem(recipe: Path | None) -> str | None:
    """Why the external recipe cannot be run, or None if it can."""
    if recipe is None or not (recipe / "run_vits_finetuning.py").is_file():
        return "SHADOW_VITS_RECIPE does not point to a checkout of the recipe"
    head = subprocess.run(["git", "-C", str(recipe), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != RECIPE_COMMIT:
        return f"the recipe checkout is not at the reviewed commit {RECIPE_COMMIT}"
    changed = subprocess.run(["git", "-C", str(recipe), "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True)
    if changed.stdout.strip():
        return "the recipe checkout has local modifications"
    if not list((recipe / "monotonic_align").rglob("core*.so")):
        return "monotonic_align is not compiled"
    return None


def _stop(process: subprocess.Popen) -> None:
    """End the launcher and the training process it started, which would otherwise keep the GPU."""
    group = hasattr(os, "killpg")
    try:
        os.killpg(process.pid, signal.SIGTERM) if group else process.terminate()
        process.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL) if group else process.kill()
    except ProcessLookupError:
        pass


def train_voice(cfg: TrainConfig, ctx, run: Path) -> dict:
    """base_model must be the converted checkpoint (generator + discriminator) made by the setup script."""
    run.mkdir(parents=True, exist_ok=True)
    ctx.progress(0.02, "prepare", "Preparing the voice dataset")
    summary = prepare_dataset(data.dataset_dir(cfg.dataset), run / "data", cfg.speaker, cfg.max_clip_seconds)
    checkpoint = data.model_dir(cfg.base_model)
    output = run / "output"
    config_file = run / "recipe_config.json"
    config_file.write_text(json.dumps(recipe_config(cfg, checkpoint, run / "data", output), indent=2),
                           encoding="utf-8")
    recipe = Path(os.environ["SHADOW_VITS_RECIPE"]) if os.environ.get("SHADOW_VITS_RECIPE") else None
    problem = recipe_problem(recipe)
    if problem:
        raise ValueError(f"Voice dataset and config were prepared in {run}, but nothing was trained: {problem}. "
                         "Run scripts/gpu/setup_vits_recipe.sh on a CUDA machine (see docs/TRAINING.md).")
    python = os.environ.get("SHADOW_VITS_PYTHON", sys.executable)
    command = [python, "-m", "accelerate.commands.launch", "run_vits_finetuning.py", str(config_file)]
    environment = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_DISABLED": "true"}
    started = time.monotonic()
    status = "completed"
    with (run / "recipe.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=recipe, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                ctx.check()
                elapsed = time.monotonic() - started
                if cfg.max_runtime_minutes and elapsed > cfg.max_runtime_minutes * 60:
                    status = "stopped_time_limit"
                    break
                ctx.progress(0.1, "train", f"External recipe running ({elapsed / 60:.0f} min), see recipe.log")
                time.sleep(5)
        finally:
            if process.poll() is None:
                _stop(process)  # progress since the recipe's last save_steps checkpoint is lost
    if status == "completed" and process.returncode != 0:
        tail = (run / "recipe.log").read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"The VITS recipe failed (exit {process.returncode}):\n{tail}")
    report = {"run": run.name, "status": status, "dataset": summary, "model_folder": str(output),
              "license": "CC-BY-NC-4.0 (inherited from MMS)", "recipe_commit": RECIPE_COMMIT,
              "quality": "not measured automatically; listen to the output before using it"}
    if status == "completed" and cfg.register_as:
        export = run / "export"
        shutil.copytree(output, export, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("checkpoint-*", "runs"))
        installed = registry.register_local(cfg.register_as, export, {
            "component": "voice", "adapter": "vits", "license": "CC-BY-NC-4.0", "base_model": cfg.base_model,
            "dataset_licenses": summary["licenses"]})
        report["registered"] = {"id": cfg.register_as, "revision": installed["revision"]}
    (run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
