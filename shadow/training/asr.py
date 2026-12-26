"""Whisper ASR LoRA fine-tuning: the task object of the shared training loop, plus CTranslate2 export.

Dataset records are {"audio", "text", "license", ...}, audio relative to the dataset folder. `consent` is not
required: it concerns synthesising a person's voice, and public ASR corpora do not record it.
The merged model is converted to CTranslate2 and measured with faster-whisper, which is how the studio runs
it, against the converted starting model. It is registered only if that character error rate is lower.
Clips are decoded whole (no VAD or long-file chunking), so these figures are clip-level.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from shadow import config, registry
from shadow.training import adapters, data
from shadow.training.config import TrainConfig

RATE = 16_000
WINDOW_SECONDS = 30  # Whisper's input window; longer clips would be cut and no longer match their text
REQUIRED = ("audio", "text", "license")


def load_audio(path: str):
    """16 kHz mono float32. Files already in that form are read directly; anything else goes through ffmpeg.

    faster_whisper.audio.decode_audio is not used: with the installed PyAV (19) it raises TypeError.
    """
    import numpy as np
    import soundfile

    try:
        info = soundfile.info(path)
        if info.samplerate == RATE and info.channels == 1:
            return soundfile.read(path, dtype="float32")[0]
    except RuntimeError:  # a container libsndfile cannot read
        pass
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", path, "-ac", "1",
         "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    if decoded.returncode:
        raise ValueError(f"Cannot decode audio {path}: {decoded.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(decoded.stdout, dtype=np.float32).copy()


def audio_seconds(path: Path) -> float:
    import soundfile

    try:
        return soundfile.info(str(path)).duration
    except RuntimeError:
        return len(load_audio(str(path))) / RATE


def asr_records(file: Path) -> tuple[list[dict], int]:
    """Validated records with absolute audio paths, and how many clips were left out for their length."""
    records, skipped = [], 0
    for number, record in enumerate(data.read_jsonl(file), 1):
        for key in REQUIRED:
            if not str(record.get(key, "")).strip():
                raise ValueError(f"{file.name} line {number}: {key!r} is required for ASR training")
        source = config.safe_path(file.parent / record["audio"], roots=(file.parent,))
        if not source.is_file():
            raise ValueError(f"{file.name} line {number}: audio file not found: {record['audio']}")
        if not 0.1 <= audio_seconds(source) <= WINDOW_SECONDS:
            skipped += 1
            continue
        records.append({**record, "audio": str(source)})
    if not records:
        raise ValueError(f"{file.name} has no clips between 0.1 and {WINDOW_SECONDS} seconds")
    return records, skipped


def normalize(text: str, language: str) -> str:
    """Same script on both sides, so traditional against simplified characters is not counted as an error."""
    if language == "zh":
        from shadow.text import chinese

        return chinese.normalize(text)
    return text.strip()


def error_rate(outputs: list[str], references: list[str], language: str) -> float:
    from shadow.evaluation.metrics import character_error_rate

    return character_error_rate([normalize(t, language) for t in outputs],
                                [normalize(t, language) for t in references])


class AsrTask:
    text_metric = "cer"

    def __init__(self, cfg: TrainConfig, run: Path, device: str, precision: str):
        from transformers import AutoConfig

        self.cfg, self.run, self.device, self.precision = cfg, run, device, precision
        self.directory = data.model_dir(cfg.base_model)
        if AutoConfig.from_pretrained(self.directory).model_type != "whisper":
            raise ValueError("ASR training needs a Hugging Face Whisper checkpoint as base_model")
        dataset = data.dataset_dir(cfg.dataset)
        self.train_file = dataset / "train.jsonl"
        self.records, self.skipped = asr_records(self.train_file)
        self.validation, skipped = asr_records(dataset / "validation.jsonl")
        self.validation = self.validation[: cfg.eval_samples]
        self.skipped += skipped

    def prepare(self, ctx) -> None:
        from transformers import WhisperFeatureExtractor, WhisperTokenizer

        if self.skipped:
            ctx.log(f"Left out {self.skipped} clips shorter than 0.1 s or longer than {WINDOW_SECONDS} s", "warning")
        self.features = WhisperFeatureExtractor.from_pretrained(self.directory)
        self.tokenizer = WhisperTokenizer.from_pretrained(self.directory)
        names = ("<|startoftranscript|>", f"<|{self.cfg.language}|>", "<|transcribe|>", "<|notimestamps|>",
                 "<|endoftext|>")
        ids = [self.tokenizer.convert_tokens_to_ids(name) for name in names]
        missing = [n for n, i in zip(names, ids) if i is None or (i == self.tokenizer.unk_token_id
                                                                  and n != "<|endoftext|>")]
        if missing:
            raise ValueError(f"This Whisper tokenizer lacks {missing}; use a multilingual checkpoint and a "
                             "language code it knows")
        self.prefix, self.end = ids[:-1], ids[-1]
        # Byte-level tokens make Khmer transcripts long; a cut transcript teaches the model to stop early.
        room = min(self.cfg.max_target_length, 448) - len(self.prefix)
        cut = sum(len(self.tokenizer(r["text"], add_special_tokens=False)["input_ids"]) > room
                  for r in self.records + self.validation)
        if cut:
            ctx.log(f"{cut} transcripts are longer than max_target_length and will be cut; raise it (up to 448)",
                    "warning")

    def teacher(self):
        return None

    def build_model(self):
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperForConditionalGeneration

        cfg = self.cfg
        model = WhisperForConditionalGeneration.from_pretrained(self.directory).float()
        adapters.disable_layerdrop(model)
        if cfg.gradient_checkpointing:
            # Non-reentrant checkpointing needs no trainable input, which the audio encoder does not have.
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                 lora_dropout=cfg.lora_dropout,
                                                 target_modules=adapters.LORA_TARGETS))
        return model.to(self.device)

    def _inputs(self, records: list[dict]):
        clips = [load_audio(r["audio"]) for r in records]
        return self.features(clips, sampling_rate=RATE, return_tensors="pt")["input_features"].to(self.device)

    def batch(self, records: list[dict], model) -> dict:
        import torch

        limit = min(self.cfg.max_target_length, model.config.max_target_positions)
        sequences = []
        for record in records:
            text = self.tokenizer(record["text"], add_special_tokens=False)["input_ids"]
            sequences.append(self.prefix + text[: limit - len(self.prefix)] + [self.end])
        width = max(map(len, sequences)) - 1
        inputs = torch.full((len(records), width), self.end)
        labels = torch.full((len(records), width), -100)
        for row, ids in enumerate(sequences):
            inputs[row, : len(ids) - 1] = torch.tensor(ids[:-1])
            labels[row, : len(ids) - 1] = torch.tensor(ids[1:])
        return {"input_features": self._inputs(records), "decoder_input_ids": inputs.to(self.device),
                "labels": labels.to(self.device)}

    def evaluate(self, model, ctx, batch_size: int) -> dict:
        import torch

        from shadow.training.trainer import _loss

        was_training = model.training
        model.eval()
        total, tokens, outputs = 0.0, 0, []
        room = model.config.max_target_positions - len(self.prefix)
        for start in range(0, len(self.validation), batch_size):
            ctx.check()
            batch = self.batch(self.validation[start:start + batch_size], model)
            labels = batch.pop("labels")
            with torch.no_grad():
                logits = model(**batch, use_cache=False).logits
                generated = model.generate(input_features=batch["input_features"], language=self.cfg.language,
                                           task="transcribe", num_beams=self.cfg.eval_beams, do_sample=False,
                                           max_new_tokens=min(self.cfg.max_target_length, room))
            count = int((labels != -100).sum())
            total += float(_loss(logits, labels, 0.0)) * count
            tokens += count
            outputs += self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        model.train(was_training)
        cer = error_rate(outputs, [r["text"] for r in self.validation], self.cfg.language)
        return {"loss": total / max(1, tokens), "cer": cer, "samples": len(self.validation)}

    # ---- after training

    def convert(self, source: Path, destination: Path) -> Path:
        """CTranslate2 folder with everything faster-whisper needs, so that it never reaches for the network."""
        from ctranslate2.converters import TransformersConverter

        TransformersConverter(str(source)).convert(str(destination), quantization="float16")
        self.tokenizer.save_pretrained(destination)
        self.features.save_pretrained(destination)
        for name in ("tokenizer.json", "preprocessor_config.json"):
            if not (destination / name).is_file():
                raise RuntimeError(f"The converted model is missing {name}; faster-whisper could not use it")
        return destination

    def transcribe_ct2(self, folder: Path, ctx) -> list[str]:
        from faster_whisper import WhisperModel

        attempts = [("cpu", "int8")]
        if self.device == "cuda":
            attempts.insert(0, ("cuda", os.environ.get("SHADOW_GPU_COMPUTE") or "int8_float16"))
        for device, compute_type in attempts:
            try:
                model = WhisperModel(str(folder), device=device, compute_type=compute_type, local_files_only=True)
                outputs = []
                for record in self.validation:
                    ctx.check()
                    segments, _ = model.transcribe(
                        load_audio(record["audio"]), language=self.cfg.language, task="transcribe",
                        beam_size=self.cfg.eval_beams, temperature=0.0, condition_on_previous_text=False,
                        without_timestamps=True, vad_filter=False)
                    outputs.append("".join(segment.text for segment in segments))
                return outputs
            except (RuntimeError, ValueError) as error:
                if (device, compute_type) == attempts[-1]:
                    raise
                ctx.log(f"CTranslate2 failed on the GPU, measuring on CPU instead: {error}", "warning")

    def finish(self, best: dict, report: dict, ctx, batch_size: int) -> None:
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperForConditionalGeneration

        cfg = self.cfg
        model = get_peft_model(
            WhisperForConditionalGeneration.from_pretrained(self.directory).float(),
            LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules=adapters.LORA_TARGETS))
        adapters.load_trainable_state(model, best, "lora")
        model = model.merge_and_unload()
        model.config.use_cache = True
        merged = config.unique_path(self.run / "model")
        model.save_pretrained(merged)
        self.tokenizer.save_pretrained(merged)
        self.features.save_pretrained(merged)
        del model

        ctx.progress(0.96, "convert", "Converting to CTranslate2 and measuring with faster-whisper")
        converted = self.convert(merged, config.unique_path(self.run / "ct2"))
        starting = self.convert(self.directory, config.unique_path(self.run / "ct2_base"))
        references = [r["text"] for r in self.validation]
        before = error_rate(self.transcribe_ct2(starting, ctx), references, cfg.language)
        after = error_rate(self.transcribe_ct2(converted, ctx), references, cfg.language)
        report.update(model_folder=str(merged), ct2_folder=str(converted), exported_base_cer=before,
                      exported_cer=after, improved=after < before)
        if not cfg.register_as:
            return
        if not report["improved"]:
            ctx.log(f"Not registered: CER {after:.4f} with faster-whisper is not below the starting model's "
                    f"{before:.4f}", "warning")
            return
        from shadow.training.trainer import _base_meta

        installed = registry.register_local(cfg.register_as, converted, {
            "license": "unknown", **_base_meta(cfg.base_model), "component": "asr", "adapter": "faster-whisper",
            "format": "CTranslate2", "languages": [cfg.language], "base_model": cfg.base_model, "method": "lora",
            "dataset_licenses": sorted({str(r["license"]) for r in self.records}), "validation_cer": after})
        report["registered"] = {"id": cfg.register_as, "revision": installed["revision"]}
