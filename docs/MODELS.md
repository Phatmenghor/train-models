# Models and licenses

Pinned revisions are in `config/models.yaml`. Repository facts checked 2026-12-25.

## Installed and run here
| Component | Model | License | Commercial use | Parameters | Size on disk |
|---|---|---|---|---|---|
| ASR | Systran/faster-whisper-base | MIT | yes | ~74 M | 148 MB |
| ASR | Systran/faster-whisper-small | MIT | yes | ~244 M | 486 MB |
| Translate | michaelfeil/ct2fast-m2m100_418M | MIT | yes | ~418 M | 977 MB |
| Translate | JustFrederik/nllb-200-distilled-600M-ct2-int8 | CC-BY-NC-4.0 | **no** | ~600 M | 647 MB |
| Voice | facebook/mms-tts-khm (1 speaker) | CC-BY-NC-4.0 | **no** | 36 M | 145 MB |
| Speaker | pyannote-segmentation-3.0 + 3D-Speaker CAM++ (ONNX) | MIT, Apache-2.0 | yes | not published | 34 MB |
| Audio | Spleeter 2-stem INT8 (ONNX) | MIT | yes | not published | 52 MB |

Parameter counts are the publishers' nominal figures. Khmer support: NLLB and M2M100 list `km`;
Whisper is used for Chinese only.

## What the baselines showed
- **M2M100 418M produces unusable Khmer** although it translates the same lines into good English.
  It is not a default. It remains useful as a permissively licensed starting point for fine-tuning.
- **NLLB 600M is clearly better** but still makes meaning errors on dialogue, and is non-commercial.
- **There is no commercially usable model yet for Khmer voice or for good Khmer translation.**

## Candidates not yet run
| Model | Why | Note |
|---|---|---|
| tencent/Hy-MT2-1.8B (GGUF Q4, 1.1 GB) | Apache-2.0, lists `km`, takes context | build with `INSTALL_LLM=1`; adapter untested |
| tencent/Hy-MT3-1.8B | newer, Apache-2.0 | no adapter entry yet |
| tencent/HY-MT1.5-1.8B | | license excludes the EU, UK and South Korea |
| Qwen3 0.6B–1.7B | Apache-2.0 | Khmer quality unverified |
| sengtha/khmer-tts-female-v2 (ONNX) | CC-BY-SA-4.0, commercial-friendly voice | needs an adapter and a listening test |
| openbmb/VoxCPM2 | Apache-2.0, lists Khmer, expressive | tried on the 16 GB M1 Pro: swap reached 17 GB, no audio; removed |
| SenseVoice, Paraformer | lighter Mandarin ASR | no adapter |
