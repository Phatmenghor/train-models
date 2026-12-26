# Optimisation

Job `optimize` / `POST /optimize/jobs` (`GET /optimize/operations`, `GET /optimize/reports`).

| Operation | Applies to | Result |
|---|---|---|
| `ct2_int8`, `ct2_int8_float16`, `ct2_float16` | M2M100, NLLB | CTranslate2 folder (the inference format). On CPU, float16 variants are computed in a wider type. |
| `fp16` | translation, VITS | Hugging Face folder in lower precision (CPU speed may get worse) |
| `bf16` | translation | VITS is refused: it fails numerically in bf16 (seen on a tiny model) |
| `onnx` | VITS | deterministic export (both noise scales 0); accepted only if onnxruntime matches torch on two input lengths. **Unverified:** needs the `onnx` package, which is not in the requirements |
| `dynamic_int8` | torch models (Linear layers only) | `dynamic_int8.pt`, loaded with `shadow.optimize.measure.load_dynamic_int8`; little gain for VITS, which is mostly convolutions |
| `vocab_prune` | - | not implemented (experimental): tokenizer, embeddings and output layer must be remapped and re-validated |
| `gguf` | - | llama.cpp LLM format; not applicable to M2M100, NLLB, VITS or Whisper (the catalog's Hy-MT2 candidate is an LLM already distributed as GGUF) |

Conversion and measurement run on the CPU, also on a GPU machine, so speed and RAM say nothing about GPU
inference. Do not use an `fp16` folder for torch inference on GTX 16xx cards (NaN); `ct2_int8_float16` is the
GPU format to try there. Whisper is not handled here: ASR training converts its own result to CTranslate2.

Params: `model`, `operation`, `dataset`, `split` (`test`), `samples` (100), `max_chrf_drop` (2.0),
`min_chrf`, `register_as`, `accept_unverified`.

Source and candidate are each loaded in a fresh process and report size on disk, parameter count (not
available from CTranslate2 files; quantisation does not change it), load time, sentences per second, peak RAM
and, with a dataset, chrF. A candidate that drops more than `max_chrf_drop` points or falls below `min_chrf`
is `rejected` and never registered. Without a dataset it is `unverified`; voice is always
`needs_listening_review` (waveform similarity is reported as an aid). Those two register only with
`accept_unverified: true`. Reports: `data/reports/optimize-*.json`. Speed and RAM are measurements of this
machine at batch 4 or less, greedy decoding.

Voice ONNX and dynamic INT8 packages use adapter names `vits-onnx` / `vits-dynamic-int8` /
`translation-dynamic-int8`, for which the studio has no inference component: they are export artefacts.
