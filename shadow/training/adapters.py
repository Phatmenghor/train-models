"""Architecture-specific parts of translation training: languages, batching, model construction, export.

M2M100 and NLLB both report model_type "m2m_100"; they differ in the tokenizer's language codes.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

from shadow.training.config import FP16_UNRELIABLE, TrainConfig

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def set_languages(tokenizer) -> tuple[str, str, str, str]:
    """Set Chinese -> Khmer on the tokenizer. Returns (family, source code, target code, target token)."""
    def known(token: str) -> bool:
        return tokenizer.convert_tokens_to_ids(token) not in (None, tokenizer.unk_token_id)

    if known("khm_Khmr"):
        found = ("nllb", "zho_Hans", "khm_Khmr", "khm_Khmr")
    elif known("__km__"):
        found = ("m2m100", "zh", "km", "__km__")
    else:
        raise ValueError("The tokenizer has no Khmer language code")
    tokenizer.src_lang, tokenizer.tgt_lang = found[1], found[2]
    return found


class Seq2Seq:
    """Tokenizer plus language settings for one M2M100 or NLLB checkpoint."""

    def __init__(self, directory: Path):
        from transformers import AutoConfig, AutoTokenizer

        model_type = AutoConfig.from_pretrained(directory).model_type
        if model_type != "m2m_100":
            raise ValueError(f"Unsupported translation architecture {model_type!r}; only M2M100 and NLLB are.")
        self.directory = directory
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        self.family, self.source, self.target, self.target_token = set_languages(self.tokenizer)
        self.target_id = self.tokenizer.convert_tokens_to_ids(self.target_token)

    def batch(self, records: list[dict], cfg: TrainConfig, model_config, device: str) -> dict:
        import torch

        encoded = self.tokenizer([r["zh"] for r in records], padding=True, truncation=True,
                                 max_length=cfg.max_source_length, return_tensors="pt")
        labels = self.tokenizer(text_target=[r["km"] for r in records], padding=True, truncation=True,
                                max_length=cfg.max_target_length, return_tensors="pt")["input_ids"]
        pad = self.tokenizer.pad_token_id
        labels = labels.masked_fill(labels == pad, -100)
        start = torch.full((len(records), 1), model_config.decoder_start_token_id)
        shifted = torch.cat([start, labels[:, :-1].masked_fill(labels[:, :-1] == -100, pad)], dim=1)
        return {"input_ids": encoded["input_ids"].to(device), "attention_mask": encoded["attention_mask"].to(device),
                "decoder_input_ids": shifted.to(device), "labels": labels.to(device)}

    def translate(self, model, texts: list[str], beams: int = 1, max_length: int = 128,
                  source_length: int | None = None) -> list[str]:
        import torch

        encoded = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=source_length or max_length,
                                 return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            output = model.generate(**encoded, forced_bos_token_id=self.target_id, num_beams=beams,
                                    do_sample=False, max_length=max_length)
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


def load_model(directory: Path, dtype=None):
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(directory)
    return model.to(dtype) if dtype is not None else model.float()


def shrink(model, layers: int):
    """A student with the first `layers` encoder/decoder layers, initialised from the given model."""
    config = copy.deepcopy(model.config)
    if layers >= max(config.encoder_layers, config.decoder_layers):
        raise ValueError(f"student_layers must be smaller than the model's {config.encoder_layers} layers")
    config.encoder_layers = min(layers, config.encoder_layers)
    config.decoder_layers = min(layers, config.decoder_layers)
    student = type(model)(config)
    wanted = student.state_dict()
    source = model.state_dict()
    student.load_state_dict({name: source[name] for name in wanted})
    student.tie_weights()
    return student


def disable_layerdrop(model) -> None:
    """M2M100/NLLB skip whole layers at random while training. A skipped step can leave no trainable
    parameter in the graph (certain with LoRA on a shallow student), which crashes the backward pass."""
    for module in model.modules():
        if hasattr(module, "layerdrop"):
            module.layerdrop = 0.0


def require_qlora() -> None:
    import torch

    if not torch.cuda.is_available():
        raise ValueError("QLoRA needs an NVIDIA CUDA GPU; none is available. Use method: lora.")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise ValueError("QLoRA needs the bitsandbytes package, which is not installed. Use method: lora.")


def qlora_compute_dtype():
    """4-bit layers compute in this type. Not fp16 on GTX 16xx (NaN)."""
    import torch

    properties = torch.cuda.get_device_properties(0)
    if properties.major >= 8:
        return torch.bfloat16
    return torch.float32 if FP16_UNRELIABLE.search(properties.name) else torch.float16


def build_model(cfg: TrainConfig, directory: Path, device: str):
    """The model to be trained, with trainable parameters selected according to cfg.method."""
    if cfg.method == "qlora":
        require_qlora()
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForSeq2SeqLM, BitsAndBytesConfig

        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=qlora_compute_dtype())
        model = AutoModelForSeq2SeqLM.from_pretrained(directory, quantization_config=quantization,
                                                      device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
        disable_layerdrop(model)
        return get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                lora_dropout=cfg.lora_dropout, target_modules=LORA_TARGETS))
    model = load_model(directory)
    if cfg.student_layers:
        model = shrink(model, cfg.student_layers)
    disable_layerdrop(model)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if cfg.method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                 lora_dropout=cfg.lora_dropout, target_modules=LORA_TARGETS))
        if cfg.gradient_checkpointing:
            model.enable_input_require_grads()
    return model.to(device)


def trainable_state(model, method: str) -> dict:
    """What a checkpoint must hold: the adapter for (Q)LoRA, otherwise the whole model."""
    if method in ("lora", "qlora"):
        return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    # Tied weights (the shared embedding appears under four names) are copied off the GPU once, not each time.
    copies: dict = {}
    state = {}
    for name, tensor in model.state_dict().items():
        key = (tensor.data_ptr(), tensor.shape, tensor.dtype)
        if key not in copies:
            copies[key] = tensor.detach().cpu()
        state[name] = copies[key]
    return state


def load_trainable_state(model, state: dict, method: str) -> None:
    if method in ("lora", "qlora"):
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Checkpoint does not match this model: {result.unexpected_keys[:3]}")
    else:
        model.load_state_dict(state)


def export_model(cfg: TrainConfig, directory: Path, state: dict, tokenizer, destination: Path) -> None:
    """Write a plain Hugging Face folder (LoRA merged into the base weights)."""
    if cfg.method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model

        base = load_model(directory)
        if cfg.student_layers:
            raise ValueError("student_layers cannot be combined with LoRA export")
        model = get_peft_model(base, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                target_modules=LORA_TARGETS))
        load_trainable_state(model, state, "lora")
        model = model.merge_and_unload()
    else:
        model = load_model(directory)
        if cfg.student_layers:
            model = shrink(model, cfg.student_layers)
        model.load_state_dict(state)
    model.config.use_cache = True
    model.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
