"""Real training, resume, distillation and optimisation on tiny randomly initialised models built locally.
No downloads. Nothing here says anything about translation quality."""
from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path

import pytest

from shadow import config, jobs, registry
from shadow.training import adapters, smoke, trainer, voice
from shadow.training.config import load_config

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
