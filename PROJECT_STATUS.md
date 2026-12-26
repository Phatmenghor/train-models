# Project Status

> **Correction (2026-12-26):** earlier movie timing figures were measured on wrong ASR timestamps. See [reports/final/TIMING_AND_QUALITY_2026-12-26.md](reports/final/TIMING_AND_QUALITY_2026-12-26.md).

Shadow AI Studio · 2026-12-26T16:53:19+07:00 · Windows evidence before shutdown

Dashboard evidence covers 27 of 32 required checks (84%). This percentage measures local workflow evidence. Human acceptance and commercial rights remain separate.

| Area | State | Evidence |
| --- | --- | --- |
| Environment Setup | completed | 5/5 required complete |
| Model Management | completed | 5/5 required complete |
| Dataset Preparation | blocked | 1/3 required complete · 2 blocked |
| Automated Testing | completed | 1/1 required complete |
| AI Model Testing | completed | 5/5 required complete |
| Real Movie Testing | completed | 4/4 required complete |
| Model Training | blocked | 1/3 required complete · 2 blocked |
| Baseline Optimization | completed | 2/2 required complete |
| Quality Evaluation | requires_review | 1/2 required complete · 1 needs review |
| Baseline Export | completed | 2/2 required complete |


## Shutdown complete

The desktop closed. Monitoring ended and the CPU worker, GPU worker and API are stopped. The database backup passed SQLite integrity checking with 39 completed, four cancelled, two failed and zero active jobs. The isolated clip experiment finished separately. Volumes and original artifacts remain on Windows.

The previous regression run passed 162 tests. The latest passed 163 with 34 warnings in 179.44 s (private reports/recovery/pytest-latest.log). This predates final packaging and the macOS launcher. The monitoring log contains 122 samples, 122 responsive, peak desktop RSS 107.5 MiB and final 91.64 MiB. The ten-minute sample tracked the inherited UI during CPU processing. The later GPU job exposed a blocked heartbeat during speaker identification. The replacement monitor runs independently of the inference thread. Sampled API heartbeats were healthy across the separate diarization and movie checks.

See [benchmark results](BENCHMARK_RESULTS.md) for the last renders and [migration](MIGRATION_GUIDE.md) for restoration. Earlier reports in reports/final and reports/codex-review are historical snapshots.

The final private live-heartbeat.csv records 60 healthy samples, including 11 during job 6c46995a30e8 and 38 during the two movie retries.
