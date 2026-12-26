# macOS Benchmark Results (Apple Silicon M1 Pro)

Shadow AI Studio · 2026-12-26 · Native macOS ARM64 & ARM64 Docker CPU measurements

These results were measured directly on MacBook Pro M1 Pro (8 CPU cores, 14 GPU cores, 16 GiB unified memory, macOS 26.5.1, Python 3.12.13, `threads=4`, `repeats=2`). They are reported separately from the Windows GTX 1660 SUPER results in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

## 1. ARM64 Docker CPU Baseline vs Native macOS ARM64 CPU

| Model | Fixture | ARM64 Docker CPU (warm) | Native macOS CPU (warm) | Native Speedup | Notes |
| --- | --- | --- | --- | --- | --- |
| `asr-whisper-small` (`int8`) | 12.0 s Mandarin WAV | 3.857 s (RTF 0.338) | **1.122 s** (RTF 0.106 median) | **3.44×** | CTranslate2 4.9.5 (`int8_float32`) |
| `mt-nllb-600m` (`int8`) | 5 dialogue lines | 1.711 s (cold 5.385 s) | **0.830 s** (cold 4.258 s) | **2.06×** | CTranslate2 4.9.5 (`int8_float32`) |
| `tts-mms-khm` (`fp32`) | 3.184 s Khmer speech | 0.774 s (RTF 0.313) | **0.274 s** (RTF 0.093) | **2.82×** | PyTorch 2.14.1 CPU |

## 2. Native Apple Silicon Runtime Comparison (CPU vs MPS vs CoreML vs Metal)

Measured via `python -m scripts.benchmark_apple` in isolated offline processes (`SHADOW_OFFLINE=1`, `threads=4`):

| Model | Adapter | Runtime / Compute | Load (s) | Cold (s) | Warm (s) | Median (s) | Peak RSS (MiB) | Apple GPU % | Exact Match | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `asr-whisper-small` | `faster-whisper` | **CPU `int8_float32`** | 1.010 | 1.416 | **1.122** | **1.269** | 922.0 | idle | Yes | **Selected default** (RTF 0.106) |
| `asr-whisper-small` | `faster-whisper` | CPU `float32` | 0.572 | 2.179 | 1.900 | 2.040 | 1481.6 | idle | Yes | Slower, +560 MiB RSS |
| `asr-whisper-small` | `faster-whisper` | MPS `int8_float32` | 0.502 | 2.640 | 2.118 | 2.379 | 858.5 | 95–100% | Yes | 1.88× slower than CPU INT8 |
| `asr-whisper-small` | `faster-whisper` | MPS `float16` | 0.346 | 4.379 | 2.649 | 3.514 | 959.0 | 97–99% | Yes | 2.77× slower than CPU INT8 |
| `mt-nllb-600m` | `ct2-translation` | **CPU `int8_float32`** | 0.486 | 4.258 | **0.830** | 2.544 | **1560.8** | idle | Yes | **Selected default** (fastest warm, lowest RSS) |
| `mt-nllb-600m` | `ct2-translation` | CPU `float32` | 0.804 | 5.166 | 2.463 | 3.815 | 2949.4 | idle | Yes | 2.97× slower warm, +1.39 GiB RSS |
| `mt-nllb-600m` | `ct2-translation` | MPS `int8_float32` | 0.317 | 3.369 | 1.251 | 2.310 | 1724.4 | 98–99% | Yes | 1.51× slower warm than CPU INT8 |
| `mt-nllb-600m` | `ct2-translation` | MPS `float16` | 1.230 | 5.077 | 2.827 | 3.952 | 2833.6 | 98–99% | Yes | 3.41× slower warm than CPU INT8 |
| `mt-hymt2-1.8b-gguf` | `llama-translation` | CPU `gguf` | 1.378 | 11.371 | 11.054 | 11.212 | 2217.6 | idle | No | 49.1 CPU-s, higher RSS |
| `mt-hymt2-1.8b-gguf` | `llama-translation` | **Metal `gguf` (33/33 layers)** | **0.202** | 5.235 | **4.786** | **5.010** | **1401.7** | **92–95%** | **Yes** | **Selected on Apple Silicon** (2.24× faster than CPU, faster than Windows GTX 1660 SUPER 5.285 s) |
| `tts-mms-khm` | `vits` | **CPU `float32`** | 3.939 | **0.318** | 0.274 | **0.296** | 703.1 | idle | Yes | **Selected default** (no Metal compile delay) |
| `tts-mms-khm` | `vits` | MPS `float32` | 2.972 | 2.444 | **0.221** | 1.333 | **529.8** | 87–89% | Yes | 1.24× faster warm, −173 MiB RSS (opt-in via `SHADOW_DEVICE=mps`) |
| `tts-khm-male-vits` | `vits` | **CPU `float32`** | 3.634 | **0.305** | 0.210 | **0.257** | 667.7 | idle | Yes | **Selected default** |
| `tts-khm-male-vits` | `vits` | MPS `float32` | 3.021 | 0.880 | **0.202** | 0.541 | **528.0** | 89–92% | Yes | Slightly faster warm, −140 MiB RSS (opt-in via `SHADOW_DEVICE=mps`) |
| `tts-khm-female-vits` | `vits-onnx-graphemes` | **CPU `float32`** | 0.363 | 0.526 | **0.515** | **0.521** | 437.8 | idle | No* | **Selected default** (ONNX Runtime 1.32.0 CPU EP) |
| `tts-khm-female-vits` | `vits-onnx-graphemes` | CoreML `float32` | — | — | — | — | — | — | Fail | Incompatible (`MLModel` error `-14` on dynamic shape `{0}`; 657/2906 nodes) |
| `spk-diarization` | `sherpa-diarization` | **CPU `onnx`** | 2.960 | 0.227 | **0.187** | **0.207** | 205.4 | idle | Yes | RTF **0.0172** (`sherpa-onnx 2.0.4`) |
| `sep-spleeter` | `sherpa-separation` | **CPU `onnx-int8`** | 0.132 | 0.432 | **0.362** | **0.397** | 544.7 | idle | Yes | RTF **0.0331** (`sherpa-onnx 2.0.4`) |

\* `tts-khm-female-vits` has a stochastic VITS duration predictor in ONNX that varies slightly across repeated calls after a single `onnxruntime.set_seed()`.

## 3. End-to-End Real Mandarin Movie Benchmarks (*Spring in a Small Town*, 1948, Public Domain)

| Clip Tier | Profile / Runtime | Wall Time (s) | RTF | Delayed (Before → After) | Missing / Cut-off / Problems | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **30 s** | **Native Apple Silicon** (`standard` + Spleeter + dual VITS) | **12.78 s** | **0.43** | — | 0 / 0 / 0 | Peak RSS 1,938.5 MiB · **2.68× faster than Docker ARM64 CPU**, **6.0× faster than Windows (76.79 s)** |
| **30 s** | Docker ARM64 CPU (`standard` + Spleeter + dual VITS) | 34.31 s | 1.14 | 0 | 0 / 0 / 0 | 2.24× faster than Windows |
| **2 m (120 s)** | Docker ARM64 CPU (`standard` + Spleeter + dual VITS) | 99.09 s | 0.83 | 1 → **0** (regen 16.68 s) | 0 / 0 / 0 | 2.33× faster than Windows (230.92 s); 6/6 playback tracks passed |
| **5 m (300 s)** | **Native Apple Silicon** (`standard` + Spleeter + dual VITS) | **93.71 s** | **0.31** | — | 0 / 0 / 0 | Peak RSS **1,641.9 MiB** · **3.51× faster than Docker ARM64 CPU**, **2.87× faster than Windows (268.65 s)** |
| **5 m (300 s)** | Docker ARM64 CPU (`standard` + Spleeter + dual VITS) | 329.26 s | 1.10 | 15 → **0** (max 5.17 s → **0.0 s**) | 0 / 0 / 0 | Overruns `10 → 0`, early `2 → 0`, flagged `0`; 6/6 tracks passed full-duration unmuted `automated_media_check` |
| **15 m (900 s)** | Docker ARM64 CPU (`lite` + dual VITS, 175 lines) | 822.32 s | 0.91 | 63 → **27** (max 5.57 s → **1.44 s**) | 2/1 → **0 / 0 / 0** | Overruns `40 → 19` via Duration-Aware Hy-MT2 Metal (50 rewrites); 5/5 tracks passed full-duration unmuted `automated_media_check` |

## 4. Paired NTREX-128 Evaluation (`ntrex128-zh-km/v1`, First 30 Test Rows, Native M1 Pro)

| Model | Device / Runtime | chrF | Char BLEU | Time (s) | Lines/s |
| --- | --- | --- | --- | --- | --- |
| `mt-nllb-600m` | Native macOS CPU INT8 (`int8_float32`) | 36.82 | 41.48 | **16.93** | **1.77** |
| `mt-hymt2-1.8b-gguf` | Native macOS Apple Metal (`33/33` layers) | **38.44** | **43.67** | 82.37 | 0.36 |

## 4. Automatic Runtime Selection Policy on macOS

Based on the measured results above:
- **Docker backend (`api` + `worker`)**: Runs ARM64 CPU INT8 (`asr-whisper-small`, `mt-nllb-600m`), ONNX CPU (`spk-diarization`, `sep-spleeter`, `tts-khm-female-vits`), and PyTorch CPU (`tts-mms-khm`, `tts-khm-male-vits`). End-to-end 12 s full MP4 dubbing completed in **15.09 s** (selective 1-line regeneration in **4.04 s**).
- **Native macOS worker (`sh scripts/shadow.sh native-worker`)**: Keeps the API in Docker (`compose.native-worker.yaml`) while running a single native macOS ARM64 inference worker (refusing to start if any Docker worker is running). Automatically offloads `mt-hymt2-1.8b-gguf` to **Apple Metal** (`33/33` layers, `llama-cpp-python 0.3.38`), runs CTranslate2/ONNX on native macOS ARM64 CPU (2.1×–3.4× faster than Docker VM), and supports opt-in PyTorch MPS (`SHADOW_DEVICE=mps`) for long batch VITS synthesis.
- **MLX**: Not required for the current catalog (no MLX weights in `config/models.yaml`); CTranslate2 INT8 + `llama.cpp` Metal already deliver lower latency than Windows GTX 1660 SUPER on `mt-hymt2-1.8b-gguf` and RTF `0.106` on `asr-whisper-small`.
