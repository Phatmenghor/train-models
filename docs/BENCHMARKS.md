# Measured results

Machine: Intel i7-1165G7 (4 cores), no NVIDIA GPU, containers limited to 5 GB, CPU only. 2026-12-25.
Small samples; they show what runs and roughly how fast, not final quality.

## Speed and memory (3 repeats)
| Model | Size MB | Load s | Median latency s | Peak RSS MB | Real-time factor |
|---|---|---|---|---|---|
| asr-whisper-base | 148 | 1.8 | 3.92 | 347 | 0.069 |
| asr-whisper-small | 486 | 4.9 | 9.75 | 580 | 0.171 |
| sep-spleeter | 52 | 0.6 | 4.89 | 622 | 0.086 |
| spk-diarization | 34 | 1.1 | 5.38 | 186 | 0.094 |
| tts-mms-khm | 145 | 5.7 | 1.42 | 576 | 0.446 |
| mt-m2m100-418m | 977 | 14.8 | 1.62 | 1372 | 3.1 lines/s |
| mt-nllb-600m | 647 | 5.3 | 2.08 | 1218 | 2.4 lines/s |

## Quality
| Test | Result |
|---|---|
| Transcription CER, 6 FLEURS clips | base 21.2%, small 8.5% |
| Translation, first 100 NTREX lines, chrF | M2M100 29.4 (unusable on dialogue), NLLB 39.0 |
| Speaker count, speech separation, voice naturalness | no ground truth or listener yet |

## Movie pipeline (57 s synthetic test video)
92 s total (1.62x real time), worker peak 604 MB as reported by the pipeline. Output had video, Khmer
audio and Chinese and Khmer subtitles. Two lines were delayed (0.7 s, 1.9 s) and the last is cut off.

## Compression: M2M100 418M base to CTranslate2 INT8 (6 lines)
| | Before | After |
|---|---|---|
| Size MB | 1852 | 476 |
| Peak RSS MB | 2338 | 1215 |
| Sentences/s | 0.16 | 0.99 |
| chrF | 13.4 | 14.0 |

Six lines are far too few to claim quality is unchanged.

## Training on CPU (mechanical check)
LoRA on M2M100 418M: 4.7M trainable of 488.6M parameters, about 5 s per step (3 pairs), 2.5 GB RSS.
A 30-step job on 36 pairs was cancelled, resumed and completed: validation loss 3.95 to 3.87.

---

# Measured results on Windows 10 Pro / Ryzen 7 3700X / GTX 1660 SUPER (2026-12-26)

Machine: AMD Ryzen 7 3700X (8 cores / 16 threads), 32 GB RAM, NVIDIA GeForce GTX 1660 SUPER (6 GB VRAM, Driver 560.94, CUDA 12.6), Docker Desktop WSL2 (GPU passthrough verified).

## Component Evaluation (CPU, Docker `shadow-ai-studio:training`)
| Component | Model | License | Result |
|---|---|---|---|
| ASR | `asr-whisper-small` | MIT | 12 FLEURS clips (140.5 s): CER 6.67%, RTF 0.457, load 3.47 s |
| Translate | `mt-nllb-600m` | CC-BY-NC-4.0 | 100 NTREX-128 lines: chrF 38.84, 0.41 lines/s, 0 empty |
| Translate | `mt-hymt2-1.8b-gguf` | Apache-2.0 | 5 NTREX-128 lines: chrF 30.58, char-BLEU 31.11, load 10.5 s, 0.046 lines/s; 4 Chinese movie dialogue lines with scene context & character notes translated into natural Khmer |
| Voice | `tts-mms-khm` | CC-BY-NC-4.0 | 3 sentences (10.72 s): RTF 0.563, peak -1.49 dBFS, 0% clipped |
| Voice | `tts-khm-female-vits` | CC-BY-SA-4.0 | 3 sentences (10.26 s): RTF 0.366, peak -2.23 dBFS, 0% clipped |
| Voice (ONNX) | `tts-mms-khm` → `vits-onnx` | CC-BY-NC-4.0 | Exported 108.99 MB ONNX (down from 138.53 MB safetensors), numerical parity verified (`atol=1e-2`), synthesized Khmer WAV (`117,420 bytes`) via `VitsOnnxVoice` |
| Speaker | `spk-diarization` | MIT / Apache-2.0 | 2/3/4 speakers: dominant speaker consistency 83.8% / 81.8% / 67.7%, RTF 0.095–0.158 |
| Audio | `sep-spleeter` | MIT | 43.9 s mix: RTF 0.157, dialogue SI-SDR 10.74 dB, background SI-SDR 10.71 dB |

## Portable Component Package Exports (Verified)
- `asr-whisper-small`: 463.75 MB (23 files, 22 SHA-256 checksums)
- `mt-nllb-600m`: 617.43 MB (26 files, 25 SHA-256 checksums)
- `tts-khm-female-vits`: 109.45 MB (21 files, 20 SHA-256 checksums)
- `spk-diarization`: 32.74 MB (19 files, 18 SHA-256 checksums)
- `sep-spleeter`: 50.10 MB (19 files, 18 SHA-256 checksums)
