# Training readiness report (2026-12-26)

**Verdict: the software is ready to start local GPU/CPU experiments. It is not ready for full commercial training**, because there is still no large, clearly licensed Chinese-Khmer movie dialogue corpus or consented multi-speaker Khmer voice dataset.

## Verified on real models & Windows host
- Model download and checksums (10+ models installed, including Apache-2.0 `mt-hymt2-1.8b-gguf` and CC-BY-SA-4.0 `tts-khm-female-vits`); all five components; movie test pipeline to a dubbed MP4 (`zh-four-speakers.mp4`); manual edit and retry.
- Portable model packaging verified for all 5 components (`asr-whisper-small`, `mt-nllb-600m`, `tts-khm-female-vits`, `spk-diarization`, `sep-spleeter`).
- Real `tts-mms-khm` ONNX export (108.99 MB, parity verified) and inference via the new `vits-onnx` adapter; LoRA training with cancel and resume; Whisper ASR LoRA training (`shadow/training/asr.py`); INT8 conversion; dataset import, validation, and versioning; API and worker.
- Shadow Translator-aligned dark PySide6 desktop UI verified on Windows 10 host (PySide6 6.12.1, EN/KM screenshots, `1366x768`, `1920x1080`, `2560x1440`) and in Docker automated UI tests.
- Docker NVIDIA GPU passthrough verified (`NVIDIA GeForce GTX 1660 SUPER`, 6 GB VRAM, CUDA 12.6).

## Written but not yet verified on GPU
GPU worker training runs (CUDA mixed precision, QLoRA, VITS voice training via `finetune-hf-vits`, real-model distillation), Kaggle/Colab notebooks, paid GPU scripts, macOS and Linux hosts.

## Failed or limited
- M2M100 418M Khmer output is mostly wrong on dialogue without fine-tuning.
- Dubbed Khmer is often longer than the original: lines get delayed and the last can be cut off.
- The five "character voices" are pitch variants of one speaker. No emotion control.
- No gender, age or emotion detection; scene detection missed one of three test scenes.
- Speaker and audio separation training are not implemented (only Translation, ASR LoRA, and VITS Voice training are supported).
- Dynamic INT8 PyTorch output cannot be loaded for inference (use CTranslate2 INT8 for translation and ONNX for VITS).

## Models
| Id | Repository | Revision | License | Params | Size MB |
|---|---|---|---|---|---|
| asr-whisper-small | Systran/faster-whisper-small | 536b0662742c | MIT | ~244M (published) | 486 |
| mt-nllb-600m | JustFrederik/nllb-200-distilled-600M-ct2-int8 | 302d78f00e6f | CC-BY-NC-4.0 | ~615M (published) | 647 |
| mt-m2m100-418m-base | facebook/m2m100_418M | 55c2e61bbf05 | MIT | 483.9M (measured) | 1852 |
| tts-mms-khm | facebook/mms-tts-khm | d10bc04c9720 | CC-BY-NC-4.0 | 36.3M (measured) | 145 |
| spk-diarization | csukuangfj ONNX exports (pinned by sha256) | config/models.yaml | MIT, Apache-2.0 | not counted | 34 |
| sep-spleeter | csukuangfj Spleeter INT8 | config/models.yaml | MIT | not counted | 52 |
| mt-hymt2-1.8b-gguf | tencent/Hy-MT2-1.8B-GGUF | 6c541cd9ceb0 | Apache-2.0 | 1.8B (published) | never downloaded |

Chinese and Khmer are declared languages of the translators and the voice is Khmer-only. Libraries:
torch 2.16.0 (CPU), transformers 5.27.1, ctranslate2 4.9.5, faster-whisper 1.2.1, sherpa-onnx 2.0.4,
peft 0.22.0. Images: runtime 3.0 GB, training 3.5 GB, test 4.1 GB.

## Custom training, reuse, research
- **Needs custom training:** translation (quality) and Khmer voice (multiple, commercially usable speakers).
- **Reuse for now:** Whisper, diarization, Spleeter.
- **Needs research:** a commercial-friendly translator (Hy-MT2) and voice (for example
  sengtha/khmer-tts-female-v2, CC-BY-SA-4.0, not tried), emotional Khmer speech, better separation.

## Data
No large, clearly licensed Chinese-Khmer film corpus was found. NTREX-128 (1,997 lines, news) is for
evaluation. OPUS OpenSubtitles km-zh_CN (about 140k usable lines) states no license and has no film ids.
Khmer speech: OpenSLR42 and seanghay/km-speech-corpus; check terms and consent. Targets of 10,000 pairs
and 10-20 voice hours are **not met**. Details: DATASETS.md.

## Training configuration and cost (estimates, nothing measured on a GPU)
Start: LoRA on mt-m2m100-418m-base, r=16, learning rate 1e-4, fp16, batch 32, 3 epochs (TRAINING.md).

| Job | Guess on one T4-class GPU |
|---|---|
| Translation LoRA, 10k pairs | under 1 hour |
| Translation LoRA, 200k pairs | 2-6 hours |
| Translation full fine-tune, 500k pairs | 8-30 hours |
| Voice (VITS), 10-20 hours of audio | 10-40 hours, the least certain |

Free notebook quotas change (Kaggle has been about 30 GPU hours a week; check). At an assumed rental of
USD 0.20-0.80 per hour (not looked up), a first round of translation plus voice is roughly USD 5-60.
Measure a short run before planning on any of this. Paid GPU use stays disabled unless you allow it.

## Security
Independent review done: 20 findings, fixed in code; several are covered by new tests, others were checked
by reading only. Remaining limits: SECURITY.md.
