# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 14:35 (+07) · branch `main`

## Running now (run `python3 scripts/agent/status.py` before acting)
- Docker: job cb2d4894e532 + `keep_shortening.py`/`ai_shorten_app_job.py` (logs `data/macos-preview/logs/shorten/`). Leave it.
- Isolated native instance (own queue): API :8601 + `python -m shadow.jobs` with `SHADOW_DATA=data/experiments/native`;
  professional renders 120 s de04fa3f4147, 300 s 11ad59281fe5, 900 s 4dcfa52a2936, reviewed 30 s 75e7b981a756.
  Meaning review: `SHADOW_URL=http://127.0.0.1:8601 .venv/bin/python scripts/agent/ai_review_job.py <abs folder> <job>`.
- Codex UI fixes in worktree `$SCRATCH/wt-ui` (branch agent/codex-ui), not merged yet.

## Found
- Old 30 s job was the `ultralite` profile (whisper-base, NLLB, no separation): cause of 危机, merged lines, Mandarin.
- Fixed: `lite` now separates voices when sep-spleeter is installed.

## Next, in order
1. Let 15 min `cb2d4894e532` finish its rounds; read the log (below). Do not restart it.
2. `python3 scripts/agent/status.py test`, then `docker compose --profile cpu --profile test build test`
   and `docker compose --profile test run --rm test`.
3. Check dashboard rows, update `reports/final/FULL_REPORT_2026-12-27.md` (include the lines still
   flagged), update this file and HISTORY.md, commit, push. Never commit data/.

## Running now (run `python3 scripts/agent/status.py` before acting)
- 13:58: the old run died; `keep_shortening.py` (pid 1190) restarted `ai_shorten_app_job.py` (pid 19476)
  for 30 s, 5 min, 15 min. Do not start another. Logs: `data/macos-preview/logs/shorten/`.
  When both are gone and the 15 min job still has warnings, it has had its rounds: record them.
- Job status: `curl -s http://127.0.0.1:8600/jobs/cb2d4894e532` · film outputs:
  `data/macos-preview/outputs/<folder ending in the job id>/`
- Docker `api` and `worker` (current code) and the desktop app: reuse them.

## Stale processes and locks
- The worker's queue lock is released by the OS when its process dies, and a restarted worker recovers
  interrupted jobs. The desktop lock is dropped once its process is gone. **Never delete lock files.**
- A job `running` with `worker_alive=False`: confirm no worker process or container, then
  `docker compose --profile cpu up -d worker`.
- Never restart a worker or rebuild while a job is running.

## Stays blocked (do not retry)
Rows 03.2, 03.3 (need person-reviewed data; ALT is news), 07.1, 07.2 (licensed dialogue; CUDA), 09.2 (Khmer
listener), modern film.
