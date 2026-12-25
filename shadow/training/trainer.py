"""The translation training loop: checkpointed, resumable, interruptible.

A checkpoint is written only at optimizer-step boundaries and holds model/adapter, optimizer, scheduler,
scaler, RNG states, step, epoch, data position and best score, so a resumed run repeats the uninterrupted one.
Checkpoints are loaded with torch's safe `weights_only` loader.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

from shadow import config, registry
from shadow.training import adapters, data
from shadow.training.config import DISTILL, TrainConfig, recommend_batch_size

# Changing any of these would make a resumed run a different experiment.
LOCKED = ("base_model", "dataset", "method", "batch_size", "gradient_accumulation", "seed", "teacher_model",
          "student_model", "student_layers", "lora_r", "lora_alpha", "schedule", "mix_gold")


def run_directory(cfg: TrainConfig, suffix: str = "") -> Path:
    return config.CHECKPOINTS / f"{cfg.name}{'-' + suffix if suffix else ''}"


def _atomic_save(value, path: Path) -> None:
    import torch

    partial = path.with_suffix(".tmp")
    torch.save(value, partial)
    os.replace(partial, path)


def _rng_state() -> dict:
    import torch

    state = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    import torch

    torch.set_rng_state(state["torch"])
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def checkpoints(run: Path) -> list[Path]:
    return sorted((run / "checkpoints").glob("step-*.pt"))


def load_latest(run: Path) -> dict | None:
    """Newest readable checkpoint; a truncated one (copied half way) falls back to the previous."""
    import torch

    errors = []
    for path in reversed(checkpoints(run)):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            errors.append(f"{path.name}: {error}")
    if errors:
        raise RuntimeError("No readable checkpoint: " + "; ".join(errors))
    return None


def _schedule_factor(kind: str, warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / (warmup + 1)
        if kind == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 1.0 - progress if kind == "linear" else 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def _loss(logits, labels, smoothing: float):
    import torch.nn.functional as functional

    return functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100,
                                    label_smoothing=smoothing)


def _distill_loss(student, teacher, labels, temperature: float):
    import torch.nn.functional as functional

    mask = labels != -100
    soft = functional.log_softmax(student.float()[mask] / temperature, dim=-1)
    target = functional.log_softmax(teacher.float()[mask] / temperature, dim=-1)
    return functional.kl_div(soft, target, log_target=True, reduction="batchmean") * temperature ** 2


def evaluate(model, adapter: adapters.Seq2Seq, records: list[dict], cfg: TrainConfig, device: str, ctx,
             batch_size: int) -> dict:
    """Validation loss and chrF of generated translations."""
    import torch
    from sacrebleu.metrics import CHRF

    records = records[: cfg.eval_samples]
    was_training = model.training
    model.eval()
    total, tokens, outputs = 0.0, 0, []
    for start in range(0, len(records), batch_size):
        ctx.check()
        part = records[start:start + batch_size]
        batch = adapter.batch(part, cfg, model.config, device)
        labels = batch.pop("labels")
        with torch.no_grad():
            logits = model(**batch, use_cache=False).logits
        count = int((labels != -100).sum())
        total += float(_loss(logits, labels, 0.0)) * count
        tokens += count
        use_cache = model.config.use_cache
        model.config.use_cache = True
        outputs += adapter.translate(model, [r["zh"] for r in part], cfg.eval_beams, cfg.max_target_length)
        model.config.use_cache = use_cache
    model.train(was_training)
    chrf = CHRF().corpus_score(outputs, [[r["km"] for r in records]]).score
    return {"loss": total / max(1, tokens), "chrf": chrf, "samples": len(records)}


def pseudo_labels(cfg: TrainConfig, records: list[dict], run: Path, device: str, ctx) -> list[dict]:
    """Sequence-level distillation data: the teacher's translations of the training sources. Resumable."""
    target = run / "teacher.jsonl"
    done = data.read_jsonl(target) if target.exists() else []
    if len(done) < len(records):
        teacher_adapter = adapters.Seq2Seq(data.model_dir(cfg.teacher_model))
        teacher = adapters.load_model(teacher_adapter.directory).to(device).eval()
        size = 8 if device == "cuda" else 2
        with target.open("a", encoding="utf-8") as handle:
            for start in range(len(done), len(records), size):
                ctx.check()
                part = records[start:start + size]
                outputs = teacher_adapter.translate(teacher, [r["zh"] for r in part], cfg.teacher_beams,
                                                    cfg.max_target_length)
                for record, output in zip(part, outputs):
                    handle.write(json.dumps({**record, "km": output}, ensure_ascii=False) + "\n")
                handle.flush()
                ctx.progress(0.1 * (start + len(part)) / len(records), "teacher", "Generating teacher translations")
        done = data.read_jsonl(target)
        del teacher
    return [r for r in done if r["km"].strip()]


def train(cfg: TrainConfig, ctx, run: Path | None = None) -> dict:
    import torch

    if cfg.task != "translation":
        raise ValueError("This loop trains translation models only")
    directory = data.model_dir(cfg.student_model or cfg.base_model)
    dataset = data.dataset_dir(cfg.dataset)
    records = data.translation_records(dataset / "train.jsonl")
    validation = data.translation_records(dataset / "validation.jsonl")
    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device: cuda was requested but no CUDA GPU is available")
    if cfg.method == "qlora":
        adapters.require_qlora()
    precision = cfg.precision
    if precision == "auto":
        precision = "fp32" if device == "cpu" else "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if precision == "fp16" and device == "cpu":
        raise ValueError("fp16 training needs a CUDA GPU; use fp32 (or bf16) on CPU")
    batch_size = cfg.batch_size
    if batch_size == "auto":
        batch_size = recommend_batch_size(cfg.method)["batch_size"]

    run = run or run_directory(cfg)
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    locked = {key: getattr(cfg, key) for key in LOCKED} | {"train_sha256": data.fingerprint(dataset / "train.jsonl")}
    locked_file = run / "locked.json"
    state = load_latest(run)
    if state is not None or (run / "teacher.jsonl").exists():
        previous = json.loads(locked_file.read_text(encoding="utf-8"))
        changed = [k for k in locked if previous.get(k) != locked[k] and k != "batch_size"]
        if cfg.batch_size != "auto" and previous.get("resolved_batch_size") != batch_size:
            changed.append("batch_size")
        if changed:
            raise ValueError(f"Cannot resume {run.name}: {', '.join(changed)} changed. Use a new run name.")
        batch_size = previous["resolved_batch_size"]
    else:
        locked_file.write_text(json.dumps(locked | {"resolved_batch_size": batch_size}), encoding="utf-8")
    (run / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    adapter = adapters.Seq2Seq(directory)
    if cfg.method == "distill_sequence":
        taught = pseudo_labels(cfg, records, run, device, ctx)
        records = taught + records if cfg.mix_gold else taught

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    teacher = None
    if cfg.method == "distill_logits":
        teacher_adapter = adapters.Seq2Seq(data.model_dir(cfg.teacher_model))
        if teacher_adapter.tokenizer.get_vocab() != adapter.tokenizer.get_vocab():
            raise ValueError("Logit distillation needs teacher and student to share one vocabulary "
                             "(e.g. not NLLB -> M2M100). Use method: distill_sequence.")
        teacher = adapters.load_model(teacher_adapter.directory).to(device).eval()
    model = adapters.build_model(cfg, directory, device)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]

    per_epoch = len(data.epoch_groups(len(records), batch_size, cfg.gradient_accumulation, cfg.seed, 0))
    total = cfg.max_steps or per_epoch * cfg.epochs
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _schedule_factor(cfg.schedule, int(total * cfg.warmup_ratio), total))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    autocast = (contextlib.nullcontext if precision == "fp32" else
                lambda: torch.autocast(device, dtype=torch.float16 if precision == "fp16" else torch.bfloat16))

    position = {"step": 0, "epoch": 0, "group": 0, "best": None, "baseline": None, "bad": 0,
                "pending_eval": True, "stopped_early": False, "seconds": 0.0}
    if state is not None:
        adapters.load_trainable_state(model, state["model"], cfg.method)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        position.update(state["position"])
        _set_rng_state(state["rng"])
        ctx.log(f"Resumed at step {position['step']} (epoch {position['epoch']}, position {position['group']})")

    metrics_file = run / "metrics.jsonl"
    history = data.read_jsonl(metrics_file) if metrics_file.exists() else []
    history = [h for h in history if state is not None and h["step"] <= position["step"]]
    metrics_file.write_text("".join(json.dumps(h) + "\n" for h in history), encoding="utf-8")

    board = None
    if importlib.util.find_spec("tensorboard"):
        from torch.utils.tensorboard import SummaryWriter

        board = SummaryWriter(str(run / "tensorboard"), purge_step=position["step"] or None)

    def record(entry: dict) -> None:
        history.append(entry)
        if board:
            for key in ("loss", "lr", "chrf"):
                if key in entry:
                    board.add_scalar(f"{entry['type']}/{key}", entry[key], entry["step"])
            board.flush()
        with metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    saved_at = None

    def save() -> None:
        nonlocal saved_at
        path = run / "checkpoints" / f"step-{position['step']:08d}.pt"
        _atomic_save({"model": adapters.trainable_state(model, cfg.method), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                      "position": dict(position), "rng": _rng_state()}, path)
        for old in checkpoints(run)[: -cfg.keep_checkpoints]:
            old.unlink()
        saved_at = position["step"]

    session_start, session_steps, status = time.monotonic(), 0, "completed"
    try:
        while position["pending_eval"] or (position["step"] < total and not position["stopped_early"]):
            ctx.check()
            if position["pending_eval"]:
                result = evaluate(model, adapter, validation, cfg, device, ctx, batch_size)
                record({"type": "eval", "step": position["step"], **result})
                ctx.log(f"step {position['step']}: validation loss {result['loss']:.4f}, chrF {result['chrf']:.2f}")
                score = result["chrf"] if cfg.metric == "chrf" else -result["loss"]
                if position["best"] is None:
                    position["baseline"] = position["best"] = score
                    _atomic_save(adapters.trainable_state(model, cfg.method), run / "best.pt")
                elif score > position["best"]:
                    position["best"], position["bad"] = score, 0
                    _atomic_save(adapters.trainable_state(model, cfg.method), run / "best.pt")
                else:
                    position["bad"] += 1
                    patience = cfg.early_stopping_patience
                    position["stopped_early"] = bool(patience) and position["bad"] >= patience
                position["pending_eval"] = False
                save()
                continue
            if cfg.max_runtime_minutes and time.monotonic() - session_start > cfg.max_runtime_minutes * 60:
                status = "stopped_time_limit"
                break
            started = time.monotonic()
            groups = data.epoch_groups(len(records), batch_size, cfg.gradient_accumulation, cfg.seed,
                                       position["epoch"])
            group = groups[position["group"]]
            step_loss = 0.0
            for indices in group:
                batch = adapter.batch([records[i] for i in indices], cfg, model.config, device)
                labels = batch.pop("labels")
                with autocast():
                    logits = model(**batch, use_cache=False).logits
                loss = _loss(logits, labels, cfg.label_smoothing)
                if teacher is not None:
                    with torch.no_grad(), autocast():
                        taught_logits = teacher(**batch, use_cache=False).logits
                    soft = _distill_loss(logits, taught_logits, labels, cfg.distill_temperature)
                    loss = (1 - cfg.distill_alpha) * loss + cfg.distill_alpha * soft
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Loss became {float(loss)} at step {position['step']}; lower the "
                                       "learning rate. The last checkpoint is unaffected.")
                scaler.scale(loss / len(group)).backward()
                step_loss += float(loss.detach()) / len(group)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            position["step"] += 1
            position["group"] += 1
            session_steps += 1
            position["seconds"] += time.monotonic() - started
            end_of_epoch = position["group"] >= len(groups)
            if end_of_epoch:
                position["epoch"] += 1
                position["group"] = 0
            due = position["step"] % cfg.eval_steps == 0 if cfg.eval_steps else end_of_epoch
            position["pending_eval"] = due or position["step"] >= total
            eta = (time.monotonic() - session_start) / session_steps * (total - position["step"])
            record({"type": "train", "step": position["step"], "epoch": position["epoch"], "loss": step_loss,
                    "lr": scheduler.get_last_lr()[0], "eta_seconds": round(eta)})
            ctx.progress(0.1 + 0.85 * position["step"] / total, "train",
                         f"step {position['step']}/{total} loss {step_loss:.3f} ETA {eta / 60:.1f} min")
            if position["step"] % cfg.save_steps == 0:
                save()
    except BaseException as error:
        # Pause, cancel and Ctrl+C arrive between steps: keep the work. Anything else (e.g. out of
        # memory part way through a step) must not be checkpointed.
        if type(error).__name__ in ("JobPaused", "JobCancelled", "Interrupted"):
            save()
        raise
    finally:
        if board:
            board.close()
    if saved_at != position["step"]:
        save()

    report = _report(cfg, run, position, history, total, len(records), len(validation), batch_size, device,
                     precision, "early_stopped" if position["stopped_early"] else status)
    if status == "completed":
        model_folder = config.unique_path(run / "model")
        best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        del model, teacher
        adapters.export_model(cfg, directory, best, adapter.tokenizer, model_folder)
        report["model_folder"] = str(model_folder)
        if cfg.register_as and report["improved"]:
            licenses = sorted({str(r.get("license", "unknown")) for r in records})
            base = _base_meta(cfg.student_model or cfg.base_model)
            installed = registry.register_local(cfg.register_as, model_folder, {
                "license": "unknown", **base, "component": "translate", "adapter": "hf-translation",
                "base_model": cfg.base_model, "method": cfg.method, "dataset_licenses": licenses,
                "family": adapter.family, "validation_chrf": report["best_chrf"]})
            report["registered"] = {"id": cfg.register_as, "revision": installed["revision"]}
        elif cfg.register_as:
            ctx.log("Not registered: training did not improve on the starting model", "warning")
    _write_report(run, report)
    return report


def _base_meta(reference: str) -> dict:
    """License and provenance carried over from the starting model, if it is an installed one."""
    try:
        meta = registry.get(reference)["meta"]
    except RuntimeError:
        return {}
    return {k: meta[k] for k in ("license", "license_note", "commercial_use", "repo", "homepage") if k in meta}


def _report(cfg, run, position, history, total, train_count, validation_count, batch_size, device, precision,
            status) -> dict:
    evaluations = [h for h in history if h["type"] == "eval"]
    hours = position["seconds"] / 3600
    # chrF of the checkpoint that is exported as best.
    best_value = (max(e["chrf"] for e in evaluations) if cfg.metric == "chrf"
                  else min(evaluations, key=lambda e: e["loss"])["chrf"])
    return {
        "run": run.name, "status": status, "method": cfg.method, "base_model": cfg.base_model,
        "device": device, "precision": precision, "batch_size": batch_size,
        "gradient_accumulation": cfg.gradient_accumulation, "steps": position["step"], "total_steps": total,
        "epochs_completed": position["epoch"], "train_examples": train_count,
        "validation_examples": validation_count, "metric": cfg.metric,
        "baseline_chrf": evaluations[0]["chrf"], "best_chrf": best_value,
        "final_loss": evaluations[-1]["loss"],
        "improved": position["best"] > position["baseline"],
        "training_hours": round(hours, 4),
        "estimated_cost_usd": round(hours * cfg.hourly_price_usd, 2) if cfg.hourly_price_usd else None,
    }


def _write_report(run: Path, report: dict) -> None:
    (run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Training report: {report['run']}", ""] + [f"- {k}: {v}" for k, v in report.items() if k != "run"]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
