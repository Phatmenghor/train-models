# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 14:15 (+07) · branch `main` · `~/Freelance/train-models`

## Last completed
30 s film row clean. 5 min row: 4 AI-shortening rounds done, 1 overrun, 1 late, 1 sped-up line remain.
Voice data imported; translation training test done; checkpoint and status script added.

Host tests 14:05: 233 passed (Docker test waits until no job runs).

Report: Codex wording fixes and Antigravity 30 s listening findings added; final counts still to add.
AI notes: `data/macos-preview/logs/{antigravity_listen_30s,codex_report_proofread}_2026-12-27.txt`.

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
