"""Chinese -> Khmer translation with M2M100 or NLLB, on CTranslate2 (inference) or transformers.

Both are sentence-level models: they take no scene context, character relationships or register
instructions. That is why `context` is accepted and reported as unused, not silently pretended.
"""
from __future__ import annotations

from pathlib import Path

from shadow import registry
from shadow.components.base import Component

LANGUAGES = {"m2m100": ("zh", "km"), "nllb": ("zho_Hans", "khm_Khmr")}


def load_tokenizer(directory):
    """AutoTokenizer picks the class from config.json, which CTranslate2 folders do not provide for M2M100."""
    import transformers

    m2m100 = all((Path(directory) / name).is_file() for name in ("vocab.json", "sentencepiece.bpe.model"))
    loader = transformers.M2M100Tokenizer if m2m100 else transformers.AutoTokenizer
    return loader.from_pretrained(str(directory), local_files_only=True)


def apply_glossary(text: str, glossary: dict[str, str] | None) -> str:
    """Put the required Khmer rendering into the source so the model tends to copy it through."""
    for term, wanted in sorted((glossary or {}).items(), key=lambda item: -len(item[0])):
        text = text.replace(term, f" {wanted} ")
    return text.strip()


class _Seq2Seq(Component):
    supports_context = False

    def __init__(self, model_id: str, **options):
        super().__init__(model_id, **options)
        self.family = registry.get(model_id)["meta"]["family"]
        if self.family not in LANGUAGES:
            raise ValueError(f"Unsupported translation family {self.family!r}")
        self._cache: dict[tuple, str] = {}
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(registry.path_of(self.model_id))
            self._tokenizer.src_lang = LANGUAGES[self.family][0]
        return self._tokenizer

    @property
    def target_token(self) -> str:
        code = LANGUAGES[self.family][1]
        return f"__{code}__" if self.family == "m2m100" else code

    def _generate(self, texts: list[str], options: dict) -> list[str]:
        raise NotImplementedError

    def translate(self, texts: list[str], *, glossary: dict[str, str] | None = None, num_beams: int = 4,
                  no_repeat_ngram_size: int = 3, repetition_penalty: float = 1.1, max_length: int = 200,
                  context: list[str] | None = None) -> list[str]:
        options = {"num_beams": num_beams, "no_repeat_ngram_size": no_repeat_ngram_size,
                   "repetition_penalty": repetition_penalty, "max_length": max_length}
        prepared = [apply_glossary(text, glossary) for text in texts]
        keys = [(text, *options.values()) for text in prepared]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        if missing:
            for key, output in zip(missing, self._generate([k[0] for k in missing], options)):
                self._cache[key] = output.strip()
        return [self._cache[key] for key in keys]

    def unload(self) -> None:
        self._tokenizer = None
        super().unload()


def _safe_ct2_compute_type(ctranslate2, device: str, requested: str) -> str:
    """Guard against unsupported compute types such as BF16 on Turing (sm_75) GPUs."""
    try:
        supported = set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        supported = set()
    if not supported or requested in supported:
        return requested
    if device == "cuda":
        fallbacks = ("int8_float16", "float16", "float32", "default") if "int8" in requested else (
            "float16", "int8_float16", "float32", "default")
    else:
        fallbacks = ("int8", "float32", "default")
    for candidate in fallbacks:
        if candidate in supported:
            return candidate
    return "default"


class CT2Translator(_Seq2Seq):
    def _load(self):
        import ctranslate2

        compute_type = _safe_ct2_compute_type(ctranslate2, self.device, self.compute_type)
        intra_threads = max(1, int(self.threads)) if self.device == "cpu" else 0
        return ctranslate2.Translator(str(registry.path_of(self.model_id)), device=self.device,
                                      compute_type=compute_type, intra_threads=intra_threads, inter_threads=1)

    def _generate(self, texts: list[str], options: dict) -> list[str]:
        tokenizer = self.tokenizer
        sources = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text, truncation=True, max_length=256))
                   for text in texts]
        results = self.model.translate_batch(
            sources, target_prefix=[[self.target_token]] * len(sources), beam_size=options["num_beams"],
            no_repeat_ngram_size=options["no_repeat_ngram_size"],
            repetition_penalty=options["repetition_penalty"], max_decoding_length=options["max_length"],
            batch_type="tokens", max_batch_size=2048 if self.device == "cuda" else 1024)
        outputs = []
        for result in results:
            tokens = [t for t in result.hypotheses[0] if t != self.target_token]
            outputs.append(tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True))
        return outputs


class TransformersTranslator(_Seq2Seq):
    """For freshly trained checkpoints that have not been converted yet."""

    def _load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM

        torch.set_num_threads(self.threads)
        model = AutoModelForSeq2SeqLM.from_pretrained(str(registry.path_of(self.model_id)), local_files_only=True)
        return model.to(self.device).eval()

    def _generate(self, texts: list[str], options: dict) -> list[str]:
        import torch

        tokenizer = self.tokenizer
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(**batch,
                                            forced_bos_token_id=tokenizer.convert_tokens_to_ids(self.target_token),
                                            **options)
        return tokenizer.batch_decode(generated, skip_special_tokens=True)
