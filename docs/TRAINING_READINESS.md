# Training readiness report (2026-12-25)

**Verdict: the software is ready to start experiments. It is not ready for full training**, because there is
no suitable dialogue data or voice recordings and no GPU path has ever run.

## Verified on real models (CPU)
Model download and checksums; all five components; movie test pipeline to a dubbed MP4; manual edit and
retry; model packaging (the NLLB package loaded on its own; the other five were only built); LoRA training
with cancel and resume; INT8 conversion; dataset import, validation and versioning; API and worker.
62 automated tests passed in Docker, including desktop UI automation against a test server.

## Written but not verified
GPU profiles and images, mixed precision, QLoRA, Kaggle/Colab notebooks, paid GPU scripts, VITS voice
training, distillation on real models (tiny random models only), llama.cpp translator, desktop app on a
Windows host, macOS and Linux hosts.

## Failed or limited
- M2M100 418M Khmer output is mostly wrong on dialogue.
- Dubbed Khmer is often longer than the original: lines get delayed and the last can be cut off.
- The five "character voices" are pitch variants of one speaker. No emotion control.
- No gender, age or emotion detection; scene detection missed one of three test scenes.
- ASR, speaker and separation training are not implemented.
- ONNX export is unavailable (package not installed); dynamic INT8 output cannot be loaded for inference.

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
