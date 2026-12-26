# Benchmark Results

Shadow AI Studio · 2026-12-26T16:53:19+07:00 · Generated from project_status.json

| Model | Device | chrF | Char BLEU | Lines/s | Tokens/s | Limit hits |
| --- | --- | --- | --- | --- | --- | --- |
| mt-hymt2-1.8b-gguf extended | CUDA | 36.8 | 41.12 | 0.528 | 99.68 | 8 |
| mt-hymt2-1.8b-gguf | CUDA | 29.47 | 28.94 | 0.636 | 87.43 | 73 |
| mt-m2m100-418m | CPU | 28.64 | 30.66 | 0.48 | 27.03 | — |
| mt-nllb-600m | CPU | 38.49 | 43.36 | 0.512 | 25.4 | — |
| Hy-MT selective retry | CUDA | 37.44 | 42.33 | 0.414 | — | 0 |

First 100 NTREX v2 test rows, same order. Five additional film lines have no independent reference. CPU CTranslate2 used beam 2. Hy-MT used a separate CUDA llama.cpp runtime. After the 384-token run, retrying eight length stops with a 1024-token limit took 52.19 s. No retries hit that limit. A length stop is a mechanical signal, not semantic verification. Token counts use different tokenizers. Concurrent workloads and cache state limit speed comparisons. No automatic score determines the preferred Khmer translation.

| Mandarin FLEURS · 12 clips | CER | RTF | Load s |
| --- | --- | --- | --- |
| asr-whisper-base | 12.73% | 0.113 | 2.543 |
| asr-whisper-large-v3-turbo | 1.52% | 0.153 | 20.264 |
| asr-whisper-small | 6.36% | 0.116 | 6.145 |

GTX 1660 SUPER 6 GiB, driver 560.94, PyTorch 2.14.1+cu126. Two NLLB lines took 0.356 s on CUDA vs 0.841 s on CPU after loading. Separate ONNX GPU probe ran 42 CUDA kernels. The normal Sherpa and VITS paths use CPU. See reports/recovery/gpu.md for limits and methodology.

| Job | Stage s | Lines | Late | Flags | Cut off | A/V Δ s |
| --- | --- | --- | --- | --- | --- | --- |
| recovery30s | — | 3 | 0 | 1 | 0 | 0.0 |
| 9585bd89c66e (2) | 489.04 | 220 | 0 | 1 | 0 | 0.0 |
| 9585bd89c66e | 581.26 | 220 | 71 | 10 | 0 | 0.0 |
| d1f67c954d46 | 789.44 | 204 | 97 | 8 | 0 | — |
| e1b2d625190a (2) | 197.23 | 41 | 0 | 0 | 0 | 0.0001 |
| e1b2d625190a | 230.92 | 41 | 26 | 3 | 0 | 0.0001 |
| real120s_offline | 126.26 | 39 | 26 | 3 | 0 | — |
| real300s_offline | 268.65 | 96 | 69 | 7 | 0 | — |
| a1073f22e975 | 118.147 | 96 | 1 | 1 | 0 | 0.0003 |
| 9ff184803508 | 9.623 | 3 | 0 | 1 | 0 | 0.0 |
| real30s_offline | 76.79 | 3 | 0 | 1 | 1 | — |

Late means over 250 ms. Flags count flagged translations. The inherited 15-minute output d1f67c954d46 lost a 5.738 s leading gap. Keep it as historical evidence. The 30 s repair advances the final line by 0.974 s at 1.45×. The 120 s dual-voice render assigns S1 to female VITS and S2 to male VITS. Cluster parity is an audition rule. Review identities, timing and original speech leakage.

Numbered renders include editorial drafts. They are not model-only results. Stage totals include reused checkpoints. See the canonical JSON for the Spring movie paths and SHA-256 digests.

data/outputs/spring-in-a-small-town-15min-9585bd89c66e/movie_khmer (2).mp4

data/outputs/spring_in_a_small_town_15min_b7b14bce_120s-e1b2d625190a/movie_khmer (2).mp4

## Final Windows comparison

- Model only, 9585bd89c66e. Correcting the extraction timeline restored the initial gap. In 581.26 seconds the 15-minute run produced aligned boundaries, 71 late starts and 49 overruns. Three Latin-script names yielded silence.
- Editorial regeneration succeeded. All 65 plus 18 saved Khmer drafts matched the corresponding numbered translations. Retry wall times were 174.80 s for 15 minutes and 37.03 s for two minutes. Both had zero late starts, cutoffs, missing speech or detected voice mismatches. See KNOWN_ISSUES.md for the remaining timing and language issues.
- Separate downstream-only editorial experiments 9ff184803508 and a1073f22e975 completed from existing checkpoints. These two unnumbered outputs are edited. Late starts fell from 3-line clip baseline zero to zero with the cutoff repaired, and from 69 to one on the five-minute clip. Two overruns remain there. These experiments used an isolated database. Keep the main application database for restoration.
- Compare quality_report*.json, processing_report*.json and translation*.json under the corresponding data/outputs folders. The private reports/recovery/editorial-*.json files contain the exact edits.
