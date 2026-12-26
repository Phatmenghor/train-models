"""Real training, resume, distillation and optimisation on tiny randomly initialised models built locally.
No downloads. Nothing here says anything about translation quality."""
from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path

import pytest

from shadow import config, jobs, registry
from shadow.training import adapters, asr, data, estimate, smoke, trainer, voice
from shadow.training.config import load_config, recommend_batch_size, resolve_precision

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

PAIRS = [("你好", "សួស្តី"), ("谢谢", "អរគុណ"), ("再见", "លាហើយ"), ("早上好", "អរុណសួស្តី"),
         ("晚安", "រាត្រីសួស្តី"), ("对不起", "សូមទោស"), ("没关系", "មិនអីទេ"), ("我很好", "ខ្ញុំសុខសប្បាយ"),
         ("你在哪里", "អ្នកនៅឯណា"), ("我们走吧", "តោះទៅ"), ("快跑", "រត់លឿន"), ("救命", "ជួយផង")]


class Context:
    """Same interface as jobs.JobContext; can request a pause after a number of checks."""

    def __init__(self, directory: Path, pause_after: int | None = None):
        self.directory, self.pause_after, self.checks = directory, pause_after, 0

    def check(self):
        self.checks += 1
        if self.pause_after is not None and self.checks > self.pause_after:
            raise jobs.JobPaused

    def progress(self, *_):
        pass

    def log(self, *_, **__):
        pass


def _tiny_m2m100(target: Path, seed: int = 0, layers: int = 2) -> Path:
    import sentencepiece
    from transformers import M2M100Config, M2M100ForConditionalGeneration, M2M100Tokenizer
    from transformers.models.m2m_100.tokenization_m2m_100 import FAIRSEQ_LANGUAGE_CODES

    target.mkdir(parents=True)
    corpus = target.parent / f"{target.name}.txt"
    corpus.write_text("\n".join(f"{zh}\n{km}" for zh, km in PAIRS * 5), encoding="utf-8")
    prefix = str(target / "sentencepiece.bpe")
    sentencepiece.SentencePieceTrainer.train(input=str(corpus), model_prefix=prefix, vocab_size=120,
                                             model_type="unigram", hard_vocab_limit=False,
                                             character_coverage=1.0, minloglevel=2)
    processor = sentencepiece.SentencePieceProcessor(model_file=prefix + ".model")
    vocabulary = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for index in range(processor.get_piece_size()):
        vocabulary.setdefault(processor.id_to_piece(index), len(vocabulary))
    (target / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    tokenizer = M2M100Tokenizer(vocab_file=str(target / "vocab.json"), spm_file=prefix + ".model",
                                src_lang="zh", tgt_lang="km",
                                # As in the released checkpoint: all language tokens, ids after the pieces.
                                extra_special_tokens=[f"__{code}__" for code in FAIRSEQ_LANGUAGE_CODES["m2m100"]])
    tokenizer.save_pretrained(target)
    torch.manual_seed(seed)
    model = M2M100ForConditionalGeneration(M2M100Config(
        vocab_size=len(tokenizer) + tokenizer.num_madeup_words, d_model=32, encoder_layers=layers, decoder_layers=layers,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        dropout=0.1, max_position_embeddings=256, pad_token_id=1, bos_token_id=0, eos_token_id=2,
        decoder_start_token_id=2))
    model.save_pretrained(target)
    return target


@pytest.fixture(scope="module")
def setup() -> dict:
    config.ensure_dirs()
    folder = config.DATASETS / "tiny" / "1"
    folder.mkdir(parents=True)
    for split, rows in (("train", PAIRS), ("validation", PAIRS[:4]), ("test", PAIRS[4:8])):
        (folder / f"{split}.jsonl").write_text("".join(
            json.dumps({"zh": zh, "km": km, "source": split, "license": "test-only"}, ensure_ascii=False) + "\n"
            for zh, km in rows), encoding="utf-8")
    return {"student": _tiny_m2m100(config.MODELS / "tiny-student" / "1"),
            "teacher": _tiny_m2m100(config.MODELS / "tiny-teacher" / "1", seed=7)}


def _config(setup, name, **extra):
    values = {"name": name, "base_model": str(setup["student"]), "dataset": "tiny/1", "batch_size": 2,
              "gradient_accumulation": 2, "epochs": 2, "save_steps": 2, "eval_samples": 4, "method": "lora",
              "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.1, "early_stopping_patience": 0,
              "max_target_length": 24, "max_source_length": 24, "device": "cpu", "precision": "fp32"}
    return load_config({**values, **extra})


def _final_state(run: Path) -> dict:
    return trainer.load_latest(run)


@pytest.mark.parametrize("method", ["lora", "full"])
def test_resumed_run_equals_uninterrupted(setup, method):
    whole = config.CHECKPOINTS / f"whole-{method}"
    parts = config.CHECKPOINTS / f"parts-{method}"
    report = trainer.train(_config(setup, "eq", method=method, learning_rate=1e-3), Context(whole), whole)
    # 12 records / batch 2 / accumulation 2 = 3 steps per epoch: pause in the middle of the second epoch.
    paused = Context(parts, pause_after=1)
    cfg = _config(setup, "eq", method=method, learning_rate=1e-3)
    while True:
        try:
            resumed = trainer.train(cfg, paused, parts)
            break
        except jobs.JobPaused:
            paused = Context(parts, pause_after=paused.pause_after + 2)
    first, second = _final_state(whole), _final_state(parts)
    assert report["steps"] == resumed["steps"] == 6
    assert first["position"]["epoch"] == second["position"]["epoch"] == 2
    assert first["model"].keys() == second["model"].keys()
    for name in first["model"]:
        assert torch.equal(first["model"][name], second["model"][name]), name
    assert first["scheduler"] == second["scheduler"]
    assert torch.equal(first["rng"]["torch"], second["rng"]["torch"])

    def training_losses(run):
        lines = (run / "metrics.jsonl").read_text().splitlines()
        return [(e["step"], e["loss"]) for e in map(json.loads, lines) if e["type"] == "train"]

    assert training_losses(whole) == training_losses(parts)
    exported = adapters.load_model(Path(report["model_folder"]))
    assert adapters.Seq2Seq(Path(report["model_folder"])).family == "m2m100"
    assert exported.config.encoder_layers == 2


def test_resume_refuses_changed_data_position(setup):
    with pytest.raises(ValueError, match="batch_size"):
        trainer.train(_config(setup, "eq", batch_size=3, method="lora"), Context(config.CHECKPOINTS),
                      config.CHECKPOINTS / "whole-lora")


def test_training_updates_weights_and_registers_only_if_better(setup):
    cfg = _config(setup, "learn", method="full", learning_rate=5e-3, epochs=8, metric="loss", register_as="tiny-ft")
    report = trainer.train(cfg, Context(config.CHECKPOINTS), trainer.run_directory(cfg))
    assert report["improved"] and report["registered"]["id"] == "tiny-ft"
    assert registry.get("tiny-ft")["meta"]["adapter"] == "hf-translation"


@pytest.mark.parametrize("method", ["distill_sequence", "distill_logits"])
def test_distillation_into_smaller_student(setup, method):
    cfg = _config(setup, method, method=method, teacher_model=str(setup["teacher"]), student_layers=1, epochs=1)
    run = trainer.run_directory(cfg)
    report = trainer.train(cfg, Context(run), run)
    assert report["steps"] == 3
    assert adapters.load_model(Path(report["model_folder"])).config.encoder_layers == 1
    assert (run / "teacher.jsonl").exists() == (method == "distill_sequence")


def test_layerdrop_is_off_while_training(setup):
    model = adapters.build_model(_config(setup, "drop"), setup["student"], "cpu")
    assert all(m.layerdrop == 0 for m in model.modules() if hasattr(m, "layerdrop"))


def test_config_rules():
    base = {"name": "x", "base_model": "m", "dataset": "d"}
    with pytest.raises(ValueError, match="Paid GPU"):
        load_config({**base, "platform": "paid"})
    with pytest.raises(ValueError, match="not supported"):
        load_config({**base, "task": "speaker"})
    with pytest.raises(ValueError, match="only method: full"):
        load_config({**base, "task": "voice", "method": "lora"})
    with pytest.raises(ValueError):
        load_config({**base, "name": "../escape"})
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            adapters.require_qlora()


def test_job_queue_runs_training(setup):
    params = _config(setup, "queued", epochs=1).model_dump()
    job = jobs.run_job(jobs.create("train", params)["id"])
    assert job["status"] == "completed", job["error"]
    assert job["result"]["steps"] == 3


def test_smoke_command(setup):
    result = smoke.run(setup["student"], "lora", 3)
    assert result["losses"][-1] != result["losses"][0]
    assert result["trainable_parameters"] < result["total_parameters"]


def test_optimize_measures_and_gates(setup):
    from shadow.optimize import core

    common = {"model": str(setup["student"]), "dataset": "tiny/1", "samples": 4}
    kept = core.optimize({**common, "operation": "ct2_int8", "register_as": "tiny-ct2", "max_chrf_drop": 100},
                         Context(config.JOBS / "opt1"))
    assert kept["status"] == "accepted" and kept["after"]["size_mb"] > 0 and kept["after"]["peak_rss_mb"] > 0
    assert "chrf" in kept["before"] and registry.get("tiny-ct2")["meta"]["adapter"] == "ct2-translation"
    rejected = core.optimize({**common, "operation": "bf16", "register_as": "tiny-bad", "min_chrf": 101},
                             Context(config.JOBS / "opt2"))
    assert rejected["status"] == "rejected" and "registered" not in rejected
    with pytest.raises(registry.ModelNotInstalled):
        registry.get("tiny-bad")
    for operation, message in (("gguf", "llama.cpp"), ("vocab_prune", "not implemented"), ("onnx", "VITS only")):
        with pytest.raises(ValueError, match=message):
            core.optimize({**common, "operation": operation}, Context(config.JOBS / "opt3"))


def _tiny_vits(target: Path) -> Path:
    from transformers import VitsConfig, VitsModel, VitsTokenizer

    target.mkdir(parents=True)
    characters = sorted(set("សួស្តី អរគុណច្រើនសម្រាប់ជំនួយរបស់អ្នក"))
    vocabulary = {"្": 0}
    for character in characters:
        vocabulary.setdefault(character, len(vocabulary))
    vocabulary["<unk>"] = len(vocabulary)
    (target / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    VitsTokenizer(vocab_file=str(target / "vocab.json"), pad_token="្", phonemize=False, language="khm",
                  is_uroman=False).save_pretrained(target)
    torch.manual_seed(0)
    VitsModel(VitsConfig(
        vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, ffn_dim=32,
        flow_size=16, spectrogram_bins=33, upsample_initial_channel=32, upsample_rates=[4, 4],
        upsample_kernel_sizes=[8, 8], resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3]],
        prior_encoder_num_flows=2, prior_encoder_num_wavenet_layers=2, posterior_encoder_num_wavenet_layers=2,
        duration_predictor_filter_channels=16, depth_separable_channels=2)).save_pretrained(target)
    return target


def test_optimize_voice(setup):
    from shadow.optimize import core

    model = str(_tiny_vits(config.MODELS / "tiny-vits" / "1"))
    for operation in ("fp16", "dynamic_int8"):
        report = core.optimize({"model": model, "operation": operation, "register_as": f"v-{operation}"},
                               Context(config.JOBS / f"voice-{operation}"))
        assert report["status"] == "needs_listening_review" and "registered" not in report
        assert all(0.9 < row["length_ratio"] < 1.1 for row in report["waveform_similarity"])
    with pytest.raises(ValueError, match="bf16"):
        core.optimize({"model": model, "operation": "bf16"}, Context(config.JOBS / "voice-bf16"))
    if not importlib.util.find_spec("onnx"):
        with pytest.raises(ValueError, match="`onnx` package"):
            core.optimize({"model": model, "operation": "onnx"}, Context(config.JOBS / "voice-onnx"))
    else:
        from shadow.components import create

        report = core.optimize({"model": model, "operation": "onnx", "register_as": "v-onnx",
                                "accept_unverified": True}, Context(config.JOBS / "voice-onnx"))
        assert report["status"] == "needs_listening_review" and report["registered"]["id"] == "v-onnx"
        assert registry.get("v-onnx")["meta"]["adapter"] == "vits-onnx"
        sample = config.JOBS / "voice-onnx" / "sample.wav"
        with create("v-onnx", device="cpu") as voice_component:
            voice_component.synthesize("សួស្តី", sample)
        assert sample.is_file() and sample.stat().st_size > 44


def test_voice_preparation_needs_consent_and_recipe(monkeypatch):
    folder = config.DATASETS / "voice" / "1"
    (folder / "clips").mkdir(parents=True)
    with wave.open(str(folder / "clips" / "a.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 24000)
    row = {"audio": "clips/a.wav", "text": "សួស្តី", "speaker": "s1", "consent": "signed", "license": "own"}
    for split in ("train", "validation"):
        (folder / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = voice.prepare_dataset(folder, config.DATA / "prepared")
    assert summary["train"] == 1 and (config.DATA / "prepared" / "train" / "metadata.csv").exists()

    base = config.MODELS / "voice-base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "vits"}')
    monkeypatch.delenv("SHADOW_VITS_RECIPE", raising=False)
    cfg = load_config({"name": "v", "task": "voice", "method": "full", "base_model": str(base), "dataset": "voice/1"})
    with pytest.raises(ValueError, match="nothing was trained"):
        voice.train_voice(cfg, Context(config.DATA), config.CHECKPOINTS / "v")
    assert json.loads((config.CHECKPOINTS / "v" / "recipe_config.json").read_text())["push_to_hub"] is False

    (folder / "train.jsonl").write_text(json.dumps({**row, "consent": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="consent"):
        voice.prepare_dataset(folder, config.DATA / "prepared2")


def test_api_routes(setup):
    from fastapi.testclient import TestClient

    from shadow.api import app

    client = TestClient(app)
    assert "speaker" in client.get("/training/options").json()["unsupported"]
    assert client.post("/training/validate", json={"name": "a"}).status_code == 400
    created = client.post("/training/jobs", json=_config(setup, "api").model_dump())
    assert created.status_code == 201 and created.json()["type"] == "train"
    jobs.cancel(created.json()["id"])
    assert any(r["run"] == "whole-lora" for r in client.get("/training/runs").json())
    assert client.get("/training/runs/whole-lora").json()["history"]
    assert client.get("/training/runs/nope").status_code == 404
    assert client.post("/optimize/jobs", json={"model": "m", "operation": "gguf"}).status_code == 400


# ---- 6 GB GTX 16xx behaviour (pure logic: no GPU needed)


def _gpu(name="NVIDIA GeForce GTX 1660 SUPER", vram=6144):
    return {"gpus": [{"name": name, "vram_total_mb": vram}], "ram_total_gb": 32}


def test_precision_auto_follows_the_chip():
    assert resolve_precision("auto", "cuda", ("NVIDIA GeForce GTX 1660 SUPER", 7)) == "fp32"
    assert resolve_precision("auto", "cuda", ("Quadro T1000", 7)) == "fp32"
    assert resolve_precision("auto", "cuda", ("Tesla T4", 7)) == "fp16"  # Turing, but not a 16-series part
    assert resolve_precision("auto", "cuda", ("Tesla P100-PCIE-16GB", 6)) == "fp16"
    assert resolve_precision("auto", "cuda", ("NVIDIA GeForce RTX 3060", 8)) == "bf16"
    assert resolve_precision("auto", "cpu") == "fp32"
    assert resolve_precision("fp16", "cuda", ("NVIDIA GeForce GTX 1650", 7)) == "fp16"  # explicit choice kept
    with pytest.raises(ValueError, match="no native bf16"):
        resolve_precision("bf16", "cuda", ("NVIDIA GeForce GTX 1660", 7))
    with pytest.raises(ValueError, match="CUDA"):
        resolve_precision("fp16", "cpu")


def test_batch_and_memory_limits_for_six_gigabytes():
    assert recommend_batch_size("lora", _gpu())["batch_size"] == 4
    assert recommend_batch_size("full", _gpu())["batch_size"] == 2
    assert recommend_batch_size("lora", _gpu("Tesla T4", 15360))["batch_size"] == 15
    # 483.9M parameters (measured, docs/TRAINING_READINESS.md) on a 6 GB card.
    with pytest.raises(ValueError, match="adafactor"):
        trainer.check_full_weight_memory(483_900_000, "adamw", 6 * 2**30)
    trainer.check_full_weight_memory(483_900_000, "adafactor", 6 * 2**30)
    with pytest.raises(ValueError, match="batch_size"):
        load_config({"name": "x", "base_model": "m", "dataset": "d", "batch_size": 0})
    with pytest.raises(ValueError, match="student_layers"):
        load_config({"name": "x", "base_model": "m", "dataset": "d", "method": "lora", "student_layers": 2})


def test_shipped_configs_load():
    folder = config.ROOT / "config" / "training"
    files = sorted(folder.glob("*.yaml"))
    loaded = {path.stem: load_config(path) for path in files}
    assert len(files) == 14
    for name, cfg in loaded.items():
        if not name.endswith("_smoke"):
            small = loaded[f"{name}_smoke"]
            assert small.register_as is None and small.max_steps <= 6
            # The estimator only carries a measurement over between configs that agree on these.
            for key in ("task", "method", "batch_size", "gradient_accumulation", "optimizer",
                        "gradient_checkpointing", "student_layers"):
                assert getattr(small, key) == getattr(cfg, key), (name, key)


def test_checkpoint_stores_tied_weights_once(setup):
    model = adapters.load_model(setup["student"])
    state = adapters.trainable_state(model, "full")
    assert state["model.shared.weight"] is state["model.encoder.embed_tokens.weight"]
    assert state.keys() == model.state_dict().keys()


def test_adafactor_resume_and_memory_retry(setup):
    run = config.CHECKPOINTS / "ada"
    options = dict(method="full", optimizer="adafactor", gradient_checkpointing=True, learning_rate=1e-3)
    # Stop before the first optimizer step, then retry with a smaller batch in the same run folder.
    with pytest.raises(jobs.JobPaused):
        trainer.train(_config(setup, "ada", **options), Context(run, pause_after=0), run)
    with pytest.raises(jobs.JobPaused):
        trainer.train(_config(setup, "ada", batch_size=1, **options), Context(run, pause_after=8), run)
    assert json.loads((run / "locked.json").read_text())["resolved_batch_size"] == 1
    report = trainer.train(_config(setup, "ada", batch_size=1, **options), Context(run), run)
    assert report["status"] == "completed" and report["precision"] == "fp32" and report["peak_vram_mb"] is None


def test_estimate_uses_only_measured_figures(setup):
    run = config.CHECKPOINTS / "est"
    cfg = _config(setup, "est", epochs=2)
    report = trainer.train(cfg, Context(run), run)
    projected = report["estimate"]
    assert projected["total_steps"] == 6 and projected["seconds_per_step"] > 0
    assert projected["checkpoint_mb"] > 0 and projected["peak_storage_mb"] > projected["checkpoint_mb"]
    longer = estimate.estimate_run(run, _config(setup, "full-run", epochs=10))
    assert longer["total_steps"] == 30
    assert longer["training_hours"] == pytest.approx(longer["seconds_per_step"] * 30 / 3600, abs=1e-3)
    with pytest.raises(ValueError, match="batch_size"):
        estimate.estimate_run(run, _config(setup, "other", batch_size=4))
    with pytest.raises(ValueError, match="no measurements"):
        estimate.estimate_run(config.CHECKPOINTS / "nothing-here")


def test_interrupted_teacher_file_is_repaired(setup):
    run = config.CHECKPOINTS / "teacher-partial"
    run.mkdir(parents=True)
    records = [{"zh": zh, "km": km} for zh, km in PAIRS[:3]]
    (run / "teacher.jsonl").write_bytes(json.dumps(records[0]).encode() + b"\n" + b'{"zh": "cut of')
    cfg = _config(setup, "tp", method="distill_sequence", teacher_model=str(setup["teacher"]))
    assert len(trainer.pseudo_labels(cfg, records, run, "cpu", Context(run))) <= 3
    assert len((run / "teacher.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_voice_recipe_settings_for_small_gpu(monkeypatch):
    monkeypatch.setattr(voice, "recipe_precision", lambda cfg: "fp32")  # what auto gives on a GTX 16xx
    monkeypatch.setattr("shadow.hardware.detect", lambda: _gpu())
    cfg = load_config({"name": "v", "task": "voice", "method": "full", "base_model": "m", "dataset": "d",
                       "max_clip_seconds": 10})
    values = voice.recipe_config(cfg, Path("m"), Path("d"), Path("o"))
    assert values["fp16"] is False and values["per_device_train_batch_size"] == 2
    assert values["max_duration_in_seconds"] == 10


# ---- Whisper ASR (tiny random model, byte-level tokenizer, generated tones)


def _tiny_whisper(target: Path) -> Path:
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

    target.mkdir(parents=True)
    # The byte-to-character table of GPT-2 style byte-level BPE.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in printable]
    characters = [chr(b) for b in printable] + [chr(256 + i) for i in range(len(rest))]
    vocabulary = {token: index for index, token in enumerate(characters)}
    (target / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    (target / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = WhisperTokenizer(str(target / "vocab.json"), str(target / "merges.txt"))
    names = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|zh|>", "<|translate|>", "<|transcribe|>",
             "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
    tokenizer.add_tokens(names + [f"<|{i * 0.02:.2f}|>" for i in range(1501)], special_tokens=True)
    tokenizer.save_pretrained(target)
    WhisperFeatureExtractor(feature_size=80).save_pretrained(target)
    ids = {name: tokenizer.convert_tokens_to_ids(name) for name in names}
    end, start = ids["<|endoftext|>"], ids["<|startoftranscript|>"]
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=len(vocabulary) + len(names) + 1501, num_mel_bins=80, d_model=16, encoder_layers=1,
        decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, pad_token_id=end, bos_token_id=end, eos_token_id=end, decoder_start_token_id=start,
        suppress_tokens=None, begin_suppress_tokens=None))
    generation = model.generation_config
    generation.is_multilingual = True
    generation.lang_to_id = {"<|en|>": ids["<|en|>"], "<|zh|>": ids["<|zh|>"]}
    generation.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    generation.no_timestamps_token_id = ids["<|notimestamps|>"]
    generation.suppress_tokens = generation.begin_suppress_tokens = None
    generation.alignment_heads = [[0, 0]]
    generation.max_initial_timestamp_index = 50
    generation.max_length = 448
    generation._from_model_config = False  # otherwise reloading rebuilds it and drops the language tables
    model.save_pretrained(target)
    return target


@pytest.fixture(scope="module")
def whisper() -> Path:
    import numpy as np
    import soundfile

    config.ensure_dirs()
    folder = config.DATASETS / "tones" / "1"
    (folder / "audio").mkdir(parents=True)
    rows = []
    for index, (zh, _) in enumerate(PAIRS[:8]):
        wave_data = 0.2 * np.sin(2 * np.pi * (200 + 40 * index) * np.arange(16000) / 16000)
        soundfile.write(folder / "audio" / f"{index}.wav", wave_data.astype("float32"), 16000)
        rows.append({"audio": f"audio/{index}.wav", "text": zh, "speaker": "tone", "consent": "generated",
                     "license": "test-only"})
    for split, part in (("train", rows), ("validation", rows[:3])):
        (folder / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    return _tiny_whisper(config.MODELS / "tiny-whisper" / "1")


def _asr_config(whisper, name, **extra):
    values = {"name": name, "task": "asr", "method": "lora", "base_model": str(whisper), "dataset": "tones/1",
              "batch_size": 2, "gradient_accumulation": 2, "epochs": 2, "save_steps": 1, "lora_r": 4,
              "lora_alpha": 8, "max_target_length": 24, "early_stopping_patience": 0, "device": "cpu",
              "learning_rate": 1e-2, "gradient_checkpointing": True}
    return load_config({**values, **extra})


def test_asr_config_rules(whisper):
    assert _asr_config(whisper, "a").metric == "cer"
    with pytest.raises(ValueError, match="only method: lora"):
        _asr_config(whisper, "a", method="full")
    with pytest.raises(ValueError, match="does not apply"):
        _asr_config(whisper, "a", metric="chrf")
    with pytest.raises(ValueError, match="'license'"):
        bad = config.DATASETS / "tones" / "bad.jsonl"
        bad.write_text(json.dumps({"audio": "x.wav", "text": "a", "consent": "c"}) + "\n", encoding="utf-8")
        asr.asr_records(bad)


def test_asr_audio_is_resampled(whisper):
    import numpy as np
    import soundfile

    clip = config.DATA / "stereo44k.wav"
    soundfile.write(clip, np.zeros((44100, 2), dtype="float32"), 44100)
    loaded = asr.load_audio(str(clip))
    assert loaded.dtype == np.float32 and loaded.ndim == 1 and abs(len(loaded) - 16000) <= 1


def test_asr_training_resumes_and_converts_for_faster_whisper(whisper):
    whole, parts = config.CHECKPOINTS / "asr-whole", config.CHECKPOINTS / "asr-parts"
    report = trainer.train(_asr_config(whisper, "asr", register_as="tiny-asr"), Context(whole), whole)
    pause = 3
    while True:
        try:
            resumed = trainer.train(_asr_config(whisper, "asr"), Context(parts, pause_after=pause), parts)
            break
        except jobs.JobPaused:
            pause += 2
    first, second = trainer.load_latest(whole), trainer.load_latest(parts)
    assert report["steps"] == resumed["steps"] == 4
    for name in first["model"]:
        assert torch.equal(first["model"][name], second["model"][name]), name
    assert {"baseline_cer", "best_cer", "exported_cer", "exported_base_cer"} <= report.keys()
    assert report["improved"] == (report["exported_cer"] < report["exported_base_cer"])
    assert ("registered" in report) == report["improved"]
    converted = Path(report["ct2_folder"])
    assert all((converted / n).is_file() for n in ("model.bin", "tokenizer.json", "preprocessor_config.json"))


def test_asr_registers_only_when_cer_improves(whisper, monkeypatch):
    from shadow.components import create

    def fake(self, folder, ctx):
        truth = [r["text"] for r in self.validation]
        return truth if folder.name == "ct2" else ["" for _ in truth]

    monkeypatch.setattr(asr.AsrTask, "transcribe_ct2", fake)  # test the gate, not the tiny model's accuracy
    run = config.CHECKPOINTS / "asr-gate"
    report = trainer.train(_asr_config(whisper, "gate", epochs=1, register_as="tiny-asr-gated"), Context(run), run)
    assert report["improved"] and registry.get("tiny-asr-gated")["meta"]["adapter"] == "faster-whisper"
    with create("tiny-asr-gated", device="cpu") as component:  # the studio's own ASR adapter loads it
        assert component.model is not None


def test_smoke_datasets_are_readable_by_the_trainers():
    smoke.make_data()
    assert len(data.translation_records(config.DATASETS / "smoke" / "1" / "train.jsonl")) == 66
    records, skipped = asr.asr_records(config.DATASETS / "smoke-asr" / "1" / "train.jsonl")
    assert len(records) == 66 and skipped == 0
