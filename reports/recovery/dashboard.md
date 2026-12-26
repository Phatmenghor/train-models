# Dashboard recovery · 26 December 2026

## Implemented and verified

The dashboard uses the same workflow calculator as headless tests. Removed the incompatible duplicate fallback that could show success from unrelated outputs. Added a movable workflow/details divider, context actions, localized group names, progress bars, required-task totals, preview of the latest saved line, task-level explanations and direct movie history. Output browsing handles numbered retries. Run All Tests previously ran only test_core.py. It now runs the full Docker test group and persists the latest summary to reports/recovery/pytest.json. Modern import validates and hashes media in a hidden background process, preserves storage safeguards and sends a server-relative path to the form.

The 15-minute tier is required. A 15min name no longer counts as a 5min movie. The historical synthetic four-speaker sample and missing or empty videos cannot substitute for a completed movie. Validation problems require review. The first 30-second export had a cutoff even though earlier readiness treated this tier as complete. Baseline exports and INT8 benchmark evidence are distinguished from custom model approval. Training framework smoke verification is read separately from full training. Commercial readiness requires explicit positive evidence of rights and training eligibility. The current dataset listing cannot attest those rights. A future change must expose validated license, consent, language and split metadata on the dataset API before those tasks can be verified directly from the list.

Windows uses one process-lifetime NVIDIA driver session for GPU 0 telemetry on the existing dashboard refresh cycle. The physical GPU card includes load, memory and temperature. Desktop mode denotes the worker profile, not proof of accelerated inference. See [NVIDIA's device query reference](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html). A direct driver sample returned 21% utilization, 1216 MiB used and 53 °C. Workflow I/O after startup moved to a bounded background pool. Identical snapshots skip tree rebuilding.

## Test evidence

Docker Compose test profile, network disabled. The selected pytest run passed 16 tests with 17 deselected in 5.52s. Command run from the repository root was `docker compose --profile test run --rm test python -m pytest tests/test_workflow.py tests/test_desktop.py -q -k 'workflow or dashboard or gpu_recon or offline_badge or live_refresh or result_review or recovery or wrong_token'`.

Windows Qt widget captures at 1536×900 used hidden windows with live API data. See dashboard_final_en.png and dashboard_final_km.png while the 2-minute test was rendering. Scores in those images are transient. Some technical descriptions remain in English. Smaller widths, complete action coverage, long-running stability, human voice matching and editorial approval were not certified by this targeted test. The history selector requests up to 500 completed movie jobs. Movie tier assignment still relies on duration and file naming and does not prove footage authorization.

Later changes added the version-specific rights attestation UI. No training permission is implied. See ../../PROJECT_STATUS.md for shutdown status.
