# macOS Benchmark Results (Apple M1 Pro, 16 GiB Unified Memory)

Updated: 2026-12-26 (distinguished clearly from historical Windows GTX 1660 SUPER benchmarks in `BENCHMARK_RESULTS.md`).

## 1. End-to-End Movie Pipeline Benchmarks (`lite` Profile, Offline)

| Movie Tier | Runtime | Wall Time | Stage Sum | Wall RTF | Peak RSS | Speedup vs Docker CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **30s** (`30.03s`) | Docker ARM64 CPU | `34.31 s` | `34.10 s` | `1.143` | — | `1.00×` |
| **30s** (`30.03s`) | **Native macOS ARM64** | **`12.78 s`** | **`12.72 s`** | **`0.426`** | `~1,400 MiB` | **`2.68×`** |
| **5m** (`300.03s`) | Docker ARM64 CPU | `329.26 s` | `329.26 s` | `1.097` | — | `1.00×` |
| **5m** (`300.03s`) | **Native macOS ARM64** | **`93.71 s`** | **`93.60 s`** | **`0.312`** | **`1,641.9 MiB`** | **`3.51×`** |
| **15m** (`900.03s`) | Docker ARM64 CPU | `822.32 s` | `602.40 s` | `0.914` | `~1,050 MiB` | `1.00×` |
| **15m** (`900.03s`) | **Native macOS ARM64** | **`263.60 s`** | **`263.35 s`** | **`0.293`** | **`1,906.0 MiB`** | **`3.12×` wall / `2.29×` stage** |

### Native 15-Minute Stage Breakdown (`263.60 s` wall, `1,906.0 MiB` peak RSS)
- `probe`: `3.41 s` · `extract`: `1.60 s` · `scenes`: `4.66 s` · `separate`: `1.19 s`
- `transcribe` (`asr-whisper-small`, CTranslate2 INT8 CPU): `48.62 s`
- `speakers` (`spk-diarization`, Sherpa ONNX CPU): `42.66 s`
- `translate` (`mt-nllb-600m`, CTranslate2 INT8 CPU): `27.00 s`
- `synthesize` (`tts-khm-female-vits` + `tts-khm-male-vits`, ONNX/VITS CPU): `75.48 s`
- `mix` (scene-level pause redistribution + leading/trailing silence trim): `44.68 s`
- `subtitles`: `0.01 s` · `render`: `10.11 s` · `validate`: `3.93 s`

## 2. Paired Translation Quality & Apple Metal Benchmark (NTREX-30 zh→km)

| Model | Backend | Device | Elapsed | chrF | Char BLEU |
| --- | --- | --- | ---: | ---: | ---: |
| `mt-nllb-600m` | CTranslate2 INT8 | Native ARM64 CPU | `16.93 s` | `36.82` | `41.48` |
| `mt-hymt2-1.8b-gguf` | `llama.cpp` Metal (`33/33` layers) | **Apple M1 Pro GPU** | `82.37 s` | **`38.44`** | **`43.67`** |

- Single-line Hy-MT2 Metal latency: `5.01 s` vs CPU `11.21 s` (**`2.24×` faster**; beats Windows GTX 1660 SUPER CUDA `5.29 s`).
- 40-line selective duration-aware Hy-MT2 Metal rewrite on 15m movie: `40.07 s` (`~1.0 s/line` warm on Apple M1 Pro Metal).

## 3. Verified Apple Silicon Runtime Policy

| Component | Recommended Runtime on M1 Pro | Verified Reason |
| --- | --- | --- |
| `mt-hymt2-1.8b-gguf` | **Native llama.cpp Metal (`33/33` layers)** | `2.24×` faster than CPU; best chrF (`38.44`) & Char BLEU (`43.67`) |
| `asr-whisper-small` | **Native ARM64 CPU INT8** | Faster than CTranslate2 experimental MPS (`1.5×–2.8×`) |
| `mt-nllb-600m` | **Native ARM64 CPU INT8** | Fast batch baseline (`27.0 s` for 175 lines) |
| `tts-khm-female-vits` | **ONNX Runtime CPU EP** | CoreML EP fails `MLModel` compilation (`error -14`) on dynamic shapes |
| `tts-khm-male-vits` / `tts-mms-khm` | **CPU FP32 (default) / MPS warm opt-in** | Lower cold latency on CPU; MPS faster warm (`0.20s/line`) |
| `spk-diarization` / `sep-spleeter` | **Native ARM64 CPU / Sherpa ONNX** | Stable, low RSS (`< 1.9 GiB` total pipeline peak) |
