"""The training loop (translation and Whisper ASR): checkpointed, resumable, interruptible.

A checkpoint is written only at optimizer-step boundaries and holds model/adapter, optimizer, scheduler,
scaler, RNG states, step, epoch, data position and best score, so a resumed run repeats the uninterrupted one.
Checkpoints are loaded with torch's safe `weights_only` loader.
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

from shadow import config, hardware, registry
from shadow.text import khmer
from shadow.training import adapters, data, estimate
from shadow.training.config import DISTILL, TrainConfig, recommend_batch_size, resolve_precision

# Changing any of these would make a resumed run a different experiment.
LOCKED = ("task", "base_model", "dataset", "method", "batch_size", "gradient_accumulation", "seed", "teacher_model",
          "student_model", "student_layers", "lora_r", "lora_alpha", "schedule", "mix_gold", "optimizer", "language")
# May change while no optimizer step has been taken, so an out-of-memory first step can be retried in place.
MEMORY_KNOBS = ("batch_size", "gradient_accumulation")
MAX_SKIPPED_STEPS = 20  # consecutive fp16 overflows before giving up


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
        # A checkpoint from a machine with more GPUs holds more states than can be restored here.
        torch.cuda.set_rng_state_all(state["cuda"][: torch.cuda.device_count()])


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
        outputs += adapter.translate(model, [r["zh"] for r in part], cfg.eval_beams, cfg.max_target_length,
                                     cfg.max_source_length)
        model.config.use_cache = use_cache
    model.train(was_training)
    hyp = [khmer.normalize(t) for t in outputs]
    ref = [khmer.normalize(r["km"]) for r in records]
    chrf = CHRF().corpus_score(hyp, [ref]).score
    return {"loss": total / max(1, tokens), "chrf": chrf, "samples": len(records)}


def pseudo_labels(cfg: TrainConfig, records: list[dict], run: Path, device: str, ctx, dtype=None) -> list[dict]:
    """Sequence-level distillation data: the teacher's translations of the training sources. Resumable."""
    target = run / "teacher.jsonl"
    if target.exists():
        written = target.read_bytes()
        if written and not written.endswith(b"\n"):  # killed while writing: drop the partial line
            target.write_bytes(written[: written.rfind(b"\n") + 1])
    done = data.read_jsonl(target) if target.exists() else []
    if len(done) < len(records):
        teacher_adapter = adapters.Seq2Seq(data.model_dir(cfg.teacher_model))
        teacher = adapters.load_model(teacher_adapter.directory, dtype).to(device).eval()
        size = 8 if device == "cuda" else 2
        with target.open("a", encoding="utf-8") as handle:
            for start in range(len(done), len(records), size):
                ctx.check()
                part = records[start:start + size]
                outputs = teacher_adapter.translate(teacher, [r["zh"] for r in part], cfg.teacher_beams,
                                                    cfg.max_target_length, cfg.max_source_length)
                for record, output in zip(part, outputs):
                    handle.write(json.dumps({**record, "km": output}, ensure_ascii=False) + "\n")
                handle.flush()
                ctx.progress(0.1 * (start + len(part)) / len(records), "teacher", "Generating teacher translations")
        done = data.read_jsonl(target)
        del teacher
    return [r for r in done if r["km"].strip()]


class TranslationTask:
    """What the loop needs to know about M2M100 / NLLB. shadow.training.asr.AsrTask is the Whisper counterpart."""

    text_metric = "chrf"

    def __init__(self, cfg: TrainConfig, run: Path, device: str, precision: str):
        self.cfg, self.run, self.device, self.precision = cfg, run, device, precision
        self.directory = data.model_dir(cfg.student_model or cfg.base_model)
        dataset = data.dataset_dir(cfg.dataset)
        self.train_file = dataset / "train.jsonl"
        self.records = data.translation_records(self.train_file)
        self.validation = data.translation_records(dataset / "validation.jsonl")

    def _dtype(self):
        """Weights of a frozen teacher: half precision where the chip computes in it reliably."""
        import torch

        return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.precision)

    def prepare(self, ctx) -> None:
        self.adapter = adapters.Seq2Seq(self.directory)
        if self.cfg.method == "distill_sequence":
            taught = pseudo_labels(self.cfg, self.records, self.run, self.device, ctx, self._dtype())
            if not taught:
                raise ValueError("The teacher produced only empty translations")
            self.records = taught + self.records if self.cfg.mix_gold else taught

    def teacher(self):
        if self.cfg.method != "distill_logits":
            return None
        other = adapters.Seq2Seq(data.model_dir(self.cfg.teacher_model))
        if other.tokenizer.get_vocab() != self.adapter.tokenizer.get_vocab():
            raise ValueError("Logit distillation needs teacher and student to share one vocabulary "
                             "(e.g. not NLLB -> M2M100). Use method: distill_sequence.")
        return adapters.load_model(other.directory, self._dtype()).to(self.device).eval()

    def build_model(self):
        return adapters.build_model(self.cfg, self.directory, self.device)

    def batch(self, records: list[dict], model) -> dict:
        return self.adapter.batch(records, self.cfg, model.config, self.device)

    def evaluate(self, model, ctx, batch_size: int) -> dict:
        return evaluate(model, self.adapter, self.validation, self.cfg, self.device, ctx, batch_size)

    def finish(self, best: dict, report: dict, ctx, batch_size: int) -> None:
        cfg = self.cfg
        folder = config.unique_path(self.run / "model")
        adapters.export_model(cfg, self.directory, best, self.adapter.tokenizer, folder)
        report["model_folder"] = str(folder)
        if cfg.method == "qlora" and report["improved"]:
            self._check_merged(folder, report, ctx, batch_size)
        if not cfg.register_as:
            return
        if not report["improved"]:
            ctx.log("Not registered: training did not improve on the starting model", "warning")
            return
        meta = {"license": "unknown", **_base_meta(cfg.student_model or cfg.base_model)}
        teacher = _base_meta(cfg.teacher_model) if cfg.method in DISTILL else {}
        if teacher.get("commercial_use") is False:  # the student learned from a non-commercial model's output
            meta.update(commercial_use=False, license=teacher.get("license", "unknown"),
                        license_note="Distilled from a non-commercial teacher.")
        licenses = sorted({str(r.get("license", "unknown")) for r in self.records})
        installed = registry.register_local(cfg.register_as, folder, {
            **meta, "component": "translate", "adapter": "hf-translation", "base_model": cfg.base_model,
            "method": cfg.method, "dataset_licenses": licenses, "family": self.adapter.family,
            "validation_chrf": report.get("exported_chrf", report["best_chrf"])})
        report["registered"] = {"id": cfg.register_as, "revision": installed["revision"]}

    def _check_merged(self, folder: Path, report: dict, ctx, batch_size: int) -> None:
        """A QLoRA adapter is trained against 4-bit weights but merged into full ones: measure that model."""
        results = {}
        for name, source in (("base", self.directory), ("merged", folder)):
            model = adapters.load_model(source).to(self.device).eval()
            results[name] = self.evaluate(model, ctx, batch_size)
            del model
            _release(self.device)
        report["exported_base_chrf"], report["exported_chrf"] = results["base"]["chrf"], results["merged"]["chrf"]
        report["improved"] = (results["merged"]["loss"] < results["base"]["loss"] if self.cfg.metric == "loss"
                              else results["merged"]["chrf"] > results["base"]["chrf"])


def make_task(cfg: TrainConfig, run: Path, device: str, precision: str):
    if cfg.task == "translation":
        return TranslationTask(cfg, run, device, precision)
    if cfg.task == "asr":
        from shadow.training.asr import AsrTask

        return AsrTask(cfg, run, device, precision)
    raise ValueError(f"This loop does not train task {cfg.task!r}")


def _release(device: str) -> None:
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def check_full_weight_memory(parameters: int, optimizer: str, vram_bytes: int, teacher_bytes: int = 0) -> None:
    """Refuse a full-weight run that cannot fit: fp32 weights and gradients, plus AdamW's two moments."""
    per_parameter = 16 if optimizer == "adamw" else 8
    needed = parameters * per_parameter + teacher_bytes
    if needed > 0.85 * vram_bytes:
        advice = "set optimizer: adafactor, " if optimizer == "adamw" else ""
        raise ValueError(f"Training all {parameters / 1e6:.0f}M parameters needs about {needed / 2**30:.1f} GB "
                         f"before activations; this GPU has {vram_bytes / 2**30:.1f} GB. To fit, {advice}"
                         "use method: lora, or a smaller student (student_layers).")


def _make_optimizer(cfg: TrainConfig, parameters):
    import torch

    kind = torch.optim.Adafactor if cfg.optimizer == "adafactor" else torch.optim.AdamW
    return kind(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def train(cfg: TrainConfig, ctx, run: Path | None = None) -> dict:
    import torch

    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device: cuda was requested but no CUDA GPU is available")
    try:
        return _train(cfg, ctx, run or run_directory(cfg), device)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("Out of GPU memory. Lower batch_size (or max_source_length/max_target_length), set "
                           f"gradient_checkpointing: true, and close other GPU programs. Details: {error}") from None
    finally:
        _release(device)  # the worker process goes on to run other models


def _train(cfg: TrainConfig, ctx, run: Path, device: str) -> dict:
    import torch

    if cfg.method == "qlora":
        adapters.require_qlora()
    precision = resolve_precision(cfg.precision, device)
    batch_size = cfg.batch_size
    if batch_size == "auto":
        info = None if device == "cuda" else {"gpus": [], "ram_total_gb": hardware.detect()["ram_total_gb"]}
        batch_size = recommend_batch_size(cfg.method, info, cfg.task, precision)["batch_size"]

    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    task = make_task(cfg, run, device, precision)
    locked = {key: getattr(cfg, key) for key in LOCKED} | {"train_sha256": data.fingerprint(task.train_file)}
    locked_file = run / "locked.json"
    state = load_latest(run)
    if state is not None or (run / "teacher.jsonl").exists():
        previous = json.loads(locked_file.read_text(encoding="utf-8"))
        changed = [k for k in locked if k in previous and previous[k] != locked[k] and k != "batch_size"]
        if cfg.batch_size != "auto" and previous.get("resolved_batch_size") != batch_size:
            changed.append("batch_size")
        untrained = state is None or state["position"]["step"] == 0
        if changed and untrained and set(changed) <= set(MEMORY_KNOBS):
            state = None
            locked_file.write_text(json.dumps(locked | {"resolved_batch_size": batch_size}), encoding="utf-8")
        elif changed:
            raise ValueError(f"Cannot resume {run.name}: {', '.join(changed)} changed. Use a new run name.")
        else:
            batch_size = previous["resolved_batch_size"]
    else:
        locked_file.write_text(json.dumps(locked | {"resolved_batch_size": batch_size}), encoding="utf-8")
    (run / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    task.prepare(ctx)
    records = task.records  # distillation replaces them

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    teacher = task.teacher()
    model = task.build_model()
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if device == "cuda" and cfg.method in ("full", *DISTILL):
        check_full_weight_memory(sum(p.numel() for p in parameters), cfg.optimizer,
                                 torch.cuda.get_device_properties(0).total_memory,
                                 sum(p.numel() * p.element_size() for p in teacher.parameters()) if teacher else 0)

    per_epoch = len(data.epoch_groups(len(records), batch_size, cfg.gradient_accumulation, cfg.seed, 0))
    total = cfg.max_steps or per_epoch * cfg.epochs
    optimizer = _make_optimizer(cfg, parameters)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _schedule_factor(cfg.schedule, int(total * cfg.warmup_ratio), total))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    autocast = (contextlib.nullcontext if precision == "fp32" else
                lambda: torch.autocast(device, dtype=torch.float16 if precision == "fp16" else torch.bfloat16))

    position = {"step": 0, "epoch": 0, "group": 0, "best": None, "baseline": None, "bad": 0,
                "pending_eval": True, "stopped_early": False, "seconds": 0.0}
    resumed = state is not None
    if resumed:
        adapters.load_trainable_state(model, state["model"], cfg.method)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        position.update(state["position"])
        _set_rng_state(state["rng"])
        ctx.log(f"Resumed at step {position['step']} (epoch {position['epoch']}, position {position['group']})")
    state = None  # a full-model checkpoint is gigabytes of host memory

    metrics_file = run / "metrics.jsonl"
    history = data.read_jsonl(metrics_file) if metrics_file.exists() else []
    history = [h for h in history if resumed and h["step"] <= position["step"]]
    metrics_file.write_text("".join(json.dumps(h) + "\n" for h in history), encoding="utf-8")

    board = None
    if importlib.util.find_spec("tensorboard"):
        from torch.utils.tensorboard import SummaryWriter

        board = SummaryWriter(str(run / "tensorboard"), purge_step=position["step"] or None)

    def record(entry: dict) -> None:
        history.append(entry)
        if board:
            for key in ("loss", "lr", "chrf", "cer"):
                if key in entry:
                    board.add_scalar(f"{entry['type']}/{key}", entry[key], entry["step"])
            board.flush()
        with metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    saved_at = None
    metric = task.text_metric

    def save() -> None:
        nonlocal saved_at
        path = run / "checkpoints" / f"step-{position['step']:08d}.pt"
        _atomic_save({"model": adapters.trainable_state(model, cfg.method), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                      "position": dict(position), "rng": _rng_state()}, path)
        for old in checkpoints(run)[: -cfg.keep_checkpoints]:
            old.unlink()
        saved_at = position["step"]

    session_start, session_steps, skipped, status = time.monotonic(), 0, 0, "completed"
    try:
        while position["pending_eval"] or (position["step"] < total and not position["stopped_early"]):
            ctx.check()
            if position["pending_eval"]:
                started = time.perf_counter()
                result = task.evaluate(model, ctx, batch_size)
                record({"type": "eval", "step": position["step"], **result,
                        "seconds": round(time.perf_counter() - started, 3)})
                ctx.log(f"step {position['step']}: validation loss {result['loss']:.4f}, "
                        f"{metric} {result[metric]:.4f}")
                # Higher is better: chrF as it is, error rate and loss negated.
                score = (-result["loss"] if cfg.metric == "loss" else
                         -result["cer"] if cfg.metric == "cer" else result["chrf"])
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
            started = time.perf_counter()
            groups = data.epoch_groups(len(records), batch_size, cfg.gradient_accumulation, cfg.seed,
                                       position["epoch"])
            group = groups[position["group"]]
            step_loss = 0.0
            for indices in group:
                batch = task.batch([records[i] for i in indices], model)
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
                    hint = "set precision: fp32" if precision == "fp16" else "lower the learning rate"
                    raise RuntimeError(f"Loss became {float(loss)} at step {position['step']}; {hint}. "
                                       "The last checkpoint is unaffected.")
                scaler.scale(loss / len(group)).backward()
                step_loss += float(loss.detach()) / len(group)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
            if not scaler.is_enabled() and not torch.isfinite(norm):  # the scaler skips these itself
                raise RuntimeError(f"Gradients became non-finite at step {position['step']}; lower the learning "
                                   "rate. The last checkpoint is unaffected.")
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = skipped + 1 if scaler.get_scale() < scale else 0
            if skipped >= MAX_SKIPPED_STEPS:
                raise RuntimeError(f"fp16 gradients overflowed {skipped} steps in a row, so nothing is being "
                                   "learned. Set precision: fp32 and use a new run name.")
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            position["step"] += 1
            position["group"] += 1
            session_steps += 1
            step_seconds = time.perf_counter() - started
            position["seconds"] += step_seconds
            end_of_epoch = position["group"] >= len(groups)
            if end_of_epoch:
                position["epoch"] += 1
                position["group"] = 0
            due = position["step"] % cfg.eval_steps == 0 if cfg.eval_steps else end_of_epoch
            position["pending_eval"] = due or position["step"] >= total
            eta = (time.monotonic() - session_start) / session_steps * (total - position["step"])
            record({"type": "train", "step": position["step"], "epoch": position["epoch"], "loss": step_loss,
                    "lr": scheduler.get_last_lr()[0], "seconds": round(step_seconds, 4), "session_step": session_steps,
                    "eta_seconds": round(eta)})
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

    report = _report(cfg, run, position, history, total, len(records), len(task.validation), batch_size, device,
                     precision, "early_stopped" if position["stopped_early"] else status, metric)
    report["peak_vram_mb"] = round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else None
    if status == "completed":
        del model, teacher, optimizer, scheduler, parameters
        _release(device)
        best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        task.finish(best, report, ctx, batch_size)
    try:
        report["estimate"] = estimate.estimate_run(run)
    except ValueError as error:
        report["estimate"] = None
        ctx.log(f"No duration estimate: {error}")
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
            status, metric) -> dict:
    evaluations = [h for h in history if h["type"] == "eval"]
    hours = position["seconds"] / 3600
    # Text metric of the checkpoint that is exported as best.
    if cfg.metric == "loss":
        best_value = min(evaluations, key=lambda e: e["loss"])[metric]
    else:
        best_value = (min if metric == "cer" else max)(e[metric] for e in evaluations)
    return {
        "run": run.name, "status": status, "task": cfg.task, "method": cfg.method, "base_model": cfg.base_model,
        "device": device, "precision": precision, "batch_size": batch_size,
        "gradient_accumulation": cfg.gradient_accumulation, "steps": position["step"], "total_steps": total,
        "epochs_completed": position["epoch"], "train_examples": train_count,
        "validation_examples": validation_count, "metric": cfg.metric,
        f"baseline_{metric}": evaluations[0][metric], f"best_{metric}": best_value,
        "final_loss": evaluations[-1]["loss"],
        "improved": position["best"] > position["baseline"],
        "training_hours": round(hours, 4),
        "estimated_cost_usd": round(hours * cfg.hourly_price_usd, 2) if cfg.hourly_price_usd else None,
    }


def _write_report(run: Path, report: dict) -> None:
    (run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Training report: {report['run']}", ""] + [f"- {k}: {v}" for k, v in report.items() if k != "run"]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
