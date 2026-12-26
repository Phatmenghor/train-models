# Next Agent Handover

Shadow AI Studio · 2026-12-26T16:53:19+07:00 · Generated from project_status.json

No active queue entries.

Open Review Results, select a line, compare both tracks and correct the Khmer or speaker. Save the line before regenerating. Choose a voice override to recast a speaker. Obtain reviewed Mandarin–Khmer dialogue and explicitly authorized Khmer recordings before commercial training. Preserve originals and independent holdouts. Check the queue before any restart.

Executed docker compose --profile cpu build api, docker compose -f compose.yaml -f compose.offline.yaml --profile gpu up -d --no-build api worker-gpu, Docker pytest, scripts.verify_resume, scripts.paired_mt, scripts.paired_asr, scripts.verify_packages, scripts.verify_movie_ui and scripts.verify_playback. GPU-specific reproductions are in reports/recovery/gpu.md. Avoid scripts/recovery_report.py until its Windows paths and private output destinations are revised. It can overwrite these documents and expose private state. Never run both queue consumers concurrently.

## First session on M1 Pro

1. Read [Mac setup](MACOS_SETUP.md) and [private restore](MIGRATION_GUIDE.md). Build CPU images and restore the fresh database before starting either service. Windows was shut down with no active jobs.
2. Compare counts with PROJECT_STATUS.md and check selected model hashes. Verify CPU health, ARM64 dependencies, desktop launch and playback before processing. Record actual Mac results separately.
3. Review [the edited movies](BENCHMARK_RESULTS.md) with a Khmer speaker. Preserve the unnumbered originals and the private drafts. Inspect KNOWN_ISSUES.md and REMAINING_TASKS.md before additional work.
4. Review TRAINING_READINESS.md and MODEL_REGISTRY.md. Do not promote a smoke checkpoint or assume training rights. Keep private inputs outside Git. The Windows project root is C:/developer/train-models and its sibling Shadow-Migration-20261226 holds the transfer archives.
