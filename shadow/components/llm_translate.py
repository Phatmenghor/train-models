"""Context-aware Chinese -> Khmer translation with a GGUF language model through llama.cpp.

Optional runtime: build the image with --build-arg INSTALL_LLM=1. Unlike the sentence models, this
one receives the surrounding lines, the glossary and character notes in its prompt.
"""
from __future__ import annotations

import os
import platform
import re

from shadow import registry
from shadow.components.base import Component

STOP_SEQUENCES = ["\n\n", "Chinese:", "中文:"]
# For lines that do not fit their time: Hy-MT2 ignores a syllable budget but obeys a plain request to be brief.
TERSE_PROMPT = ("Translate this Chinese film line into very short colloquial spoken Khmer. Use as few words as "
                "possible, drop particles and repeated words, keep names, numbers and the main meaning. "
                "Output only the Khmer:\n")
_PREFIX_RE = re.compile(
    r"""^(?:["'“「`](?:khmer(?:\s+translation)?|translation|output|ភាសាខ្មែរ)["'”」`]|(?:khmer(?:\s+translation)?|translation|output|ភាសាខ្មែរ))\s*[:：]\s*""",
    re.IGNORECASE,
)
_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("「", "」"), ("`", "`"))


def build_prompt(text: str, glossary: dict[str, str] | None, context: list[str] | None,
                 characters: str | None, target_seconds: float | None = None) -> str:
    parts = ["Translate the following Chinese movie dialogue line into natural spoken Khmer."]
    if target_seconds is not None and target_seconds > 0:
        max_syllables = max(4, int(round(target_seconds * 3.5)))
        parts.append(
            f"Keep the spoken Khmer concise and natural so it can be spoken in about {target_seconds:.1f} seconds "
            f"(roughly {max_syllables} Khmer syllables or fewer) without omitting the core meaning or numbers."
        )
    used = {term: wanted for term, wanted in (glossary or {}).items() if term in text}
    if used:
        parts.append("Use these translations: " + "; ".join(f"{k} = {v}" for k, v in used.items()))
    if characters:
        parts.append(f"Characters and relationships: {characters}")
    if context:
        parts.append("Surrounding dialogue, for context only:\n" + "\n".join(context))
    parts.append("Output only the Khmer translation of this line, without explanation:\n" + text)
    return "\n\n".join(parts)


def estimate_max_tokens(text: str, max_length: int = 200) -> int:
    """Scale output token budget tightly to source Chinese line length."""
    budget = min(256, max(48, len(text.strip()) * 4))
    return min(max_length, budget)


def sanitize_output(text: str) -> str:
    """Strip wrapper quotes and common model label prefixes from translated output."""
    cleaned = text.strip()
    while cleaned:
        before = cleaned
        if len(cleaned) >= 2:
            for left, right in _QUOTE_PAIRS:
                if cleaned.startswith(left) and cleaned.endswith(right):
                    cleaned = cleaned[len(left):-len(right)].strip()
                    break
        cleaned = _PREFIX_RE.sub("", cleaned).strip()
        if cleaned == before:
            break
    return cleaned


def _apple_metal_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import llama_cpp

        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return False


def _resolve_gpu_layers(device: str, requested: str = "auto") -> int:
    effective = (os.environ.get("SHADOW_DEVICE") or "auto").strip().lower() if requested == "auto" else requested.strip().lower()
    if effective == "cpu":
        return 0
    use_gpu = device in ("cuda", "mps") or _apple_metal_available()
    if not use_gpu:
        return 0
    raw = os.environ.get("SHADOW_LLM_GPU_LAYERS")
    if raw is None or not raw.strip():
        return -1
    return int(raw)


class LlamaTranslator(Component):
    supports_context = True
    context_window = 1024

    def __init__(self, model_id: str, **options):
        self._requested_device = options.get("device", "auto")
        super().__init__(model_id, **options)
        self._cache: dict[tuple, tuple[str, bool]] = {}
        self.last_flags: list[list[str]] = []

    def _load(self):
        try:
            from llama_cpp import Llama
        except ImportError as error:
            raise RuntimeError("llama-cpp-python is not installed; rebuild with INSTALL_LLM=1") from error
        files = registry.get(self.model_id)["meta"]["model_files"]
        model_path = str(registry.path_of(self.model_id) / files["gguf"])
        default_window = 2048 if self.model_id == "mt-hymt2-1.8b-gguf" else self.context_window
        n_ctx = int(os.environ.get("SHADOW_LLM_CTX") or default_window)
        gpu_layers = _resolve_gpu_layers(self.device, self._requested_device)
        if gpu_layers != 0:
            try:
                return Llama(model_path=model_path, n_ctx=n_ctx, n_threads=self.threads,
                             n_gpu_layers=gpu_layers, verbose=False)
            except (RuntimeError, MemoryError, ValueError):
                pass
        return Llama(model_path=model_path, n_ctx=n_ctx, n_threads=self.threads,
                     n_gpu_layers=0, verbose=False)

    def translate(self, texts: list[str], *, glossary: dict[str, str] | None = None, context: list[str] | None = None,
                  characters: str | None = None, repetition_penalty: float = 1.05, max_length: int | None = None,
                  target_seconds: float | None = None, terse_seed: int | None = None, **_unused) -> list[str]:
        self.last_flags = []
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length must be positive")
        glossary_tuple = tuple(sorted((glossary or {}).items()))
        outputs = []
        for index, text in enumerate(texts):
            nearby = context if context is not None else texts[max(0, index - 3):index] + texts[index + 1:index + 3]
            context_tuple = tuple(nearby)
            # Khmer often needs far more than four tokens per Chinese character on Hy-MT2.
            hymt = self.model_id == "mt-hymt2-1.8b-gguf"
            if hymt:
                token_budget = min(1024, max_length or 1024)
            else:
                token_budget = estimate_max_tokens(text, max_length or 200)
            cache_key = (text, context_tuple, glossary_tuple, characters or "", repetition_penalty, token_budget,
                         round(target_seconds, 2) if target_seconds else None, terse_seed)
            cached = self._cache.get(cache_key)
            if cached is None:
                prompt = build_prompt(text, glossary, nearby, characters, target_seconds=target_seconds)
                if terse_seed is not None:
                    used = "; ".join(f"{k} = {v}" for k, v in (glossary or {}).items() if k in text)
                    prompt = TERSE_PROMPT + (f"Use these translations: {used}\n" if used else "") + text
                if hymt:
                    # Reserve room for role markers and the chat template as well as the raw prompt.
                    available = self.model.n_ctx() - len(self.model.tokenize(prompt.encode("utf-8"))) - 32
                    if available < 1:
                        raise ValueError("Hy-MT2 context is full. Shorten the line or context, or increase SHADOW_LLM_CTX.")
                    token_budget = min(token_budget, available)
                # A larger allowance is only useful after a length stop. Keep the same
                # sampling seed to minimize changes to previously generated content.
                budgets = (384, token_budget) if hymt and token_budget > 384 else (token_budget,)
                for budget in budgets:
                    reply = self.model.create_chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2 if terse_seed in (None, 0) else 0.7, max_tokens=budget,
                        repeat_penalty=repetition_penalty, stop=STOP_SEQUENCES,
                        **({"seed": terse_seed or 193} if hymt else {}))
                    choice = reply["choices"][0]
                    if choice.get("finish_reason") != "length":
                        break
                cached = (sanitize_output(choice["message"]["content"]), choice.get("finish_reason") == "length")
                self._cache[cache_key] = cached
            outputs.append(cached[0])
            self.last_flags.append(["token_limit"] if cached[1] else [])
        return outputs
