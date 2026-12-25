# Architecture

Shadow AI Studio is a research, training and evaluation lab. It is not a production dubbing
application and does not integrate with Shadow Translator.

```
 desktop/ (PySide6, on the host)
      |  HTTP on 127.0.0.1:8600
 [api container]  --- SQLite (named volume) ---  [worker container]
      |                                               |
      +----------------- ./data (bind mount) ---------+
                                                      |
          jobs: download, datasets, train, distill, optimize, evaluate,
                benchmark, lab tests, movie test, export_package
```

## Decisions
| Decision | Reason |
|---|---|
| One sequential worker | Only one model is in memory at a time, so 8 GB machines survive. |
| SQLite, stdlib only | One user, one machine; no database server to run. |
| Desktop app on the host | A GUI in a container needs an X server on Windows and macOS. The app is a thin HTTP client whose only dependency is PySide6. This is the one host exception besides Docker and GPU drivers. |
| Database in a named volume | SQLite locking is unreliable on Windows/macOS bind mounts. |
| FFmpeg for video, scenes, silence, tempo, pitch, loudness, mixing | No OpenCV, PySceneDetect, Rubber Band, PyDub or Librosa needed. |
| sherpa-onnx for speakers and separation | ONNX on CPU, so no Pyannote.audio, SpeechBrain or Demucs stacks. |
| Adapter per architecture | `shadow/components/`; the catalog's `adapter` field selects one. |

## The five components
| Component | Adapter | Default model | Training |
|---|---|---|---|
| ASR | faster-whisper | Whisper small | not needed until baseline error is measured |
| Speaker | sherpa-onnx diarization | pyannote 3.0 segmentation + CAM++ | not supported |
| Audio | sherpa-onnx separation | Spleeter 2-stem | not supported |
| Translate | CTranslate2 / transformers / llama.cpp | NLLB-200 600M (non-commercial) | see TRAINING.md |
| Voice | VITS | facebook/mms-tts-khm | see TRAINING.md |

## Movie test pipeline
`shadow/pipeline.py`. Stages: probe, extract, scenes, separate, transcribe, speakers, translate,
synthesize, mix, subtitles, render, validate. Each writes its artifact into `data/jobs/<id>/` and
is recorded in `state.json`; a retried job skips finished stages. `from_stage` and `segment_ids`
redo part of a run. Manual edits to lines and speakers are preserved.

Audio background, in order of preference: a music-and-effects track, 5.1 without the centre
channel, model separation, and finally the original ducked under the new speech.

## Export packages
`shadow models package <id>` writes a zip with the weights, tokenizer and config, the adapter code,
pinned requirements, metadata, license, SHA-256 checksums, any reports that name the model, and
`INTEGRATION.md`.

## Platforms
| Host | Status |
|---|---|
| Windows + Docker Desktop (WSL2) | CPU mode; developed on this |
| Linux | CPU and NVIDIA profiles defined; not tested here |
| macOS | CPU containers only (no Metal in Docker); no native adapter provided; not tested |
| AMD / Intel GPU | no acceleration implemented |
