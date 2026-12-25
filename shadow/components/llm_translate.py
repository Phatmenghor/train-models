"""Context-aware Chinese -> Khmer translation with a GGUF language model through llama.cpp.

Optional runtime: build the image with --build-arg INSTALL_LLM=1. Unlike the sentence models, this
one receives the surrounding lines, the glossary and character notes in its prompt.
"""
from __future__ import annotations

from shadow import registry
from shadow.components.base import Component


def build_prompt(text: str, glossary: dict[str, str] | None, context: list[str] | None,
                 characters: str | None) -> str:
    parts = ["Translate the following Chinese movie dialogue line into natural spoken Khmer."]
    used = {term: wanted for term, wanted in (glossary or {}).items() if term in text}
    if used:
        parts.append("Use these translations: " + "; ".join(f"{k} = {v}" for k, v in used.items()))
    if characters:
        parts.append(f"Characters and relationships: {characters}")
    if context:
        parts.append("Surrounding dialogue, for context only:\n" + "\n".join(context))
    parts.append("Output only the Khmer translation of this line, without explanation:\n" + text)
    return "\n\n".join(parts)


class LlamaTranslator(Component):
    supports_context = True
    context_window = 2048

    def _load(self):
        try:
            from llama_cpp import Llama
        except ImportError as error:
            raise RuntimeError("llama-cpp-python is not installed; rebuild with INSTALL_LLM=1") from error
        files = registry.get(self.model_id)["meta"]["model_files"]
        return Llama(model_path=str(registry.path_of(self.model_id) / files["gguf"]), n_ctx=self.context_window,
                     n_threads=self.threads, n_gpu_layers=-1 if self.device == "cuda" else 0, verbose=False)

    def translate(self, texts: list[str], *, glossary: dict[str, str] | None = None, context: list[str] | None = None,
                  characters: str | None = None, repetition_penalty: float = 1.05, max_length: int = 200,
                  **_unused) -> list[str]:
        outputs = []
        for index, text in enumerate(texts):
            nearby = context if context is not None else texts[max(0, index - 3):index] + texts[index + 1:index + 3]
            reply = self.model.create_chat_completion(
                messages=[{"role": "user", "content": build_prompt(text, glossary, nearby, characters)}],
                temperature=0.2, max_tokens=max_length, repeat_penalty=repetition_penalty)
            outputs.append(reply["choices"][0]["message"]["content"].strip())
        return outputs
