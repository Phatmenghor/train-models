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
