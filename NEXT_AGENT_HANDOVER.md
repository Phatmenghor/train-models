# Next Agent Handover (shared memory for Claude, Codex CLI, Antigravity)

**Updated:** 2026-12-27 13:25 (+07)
**Workspace:** `/Users/shadow/Freelance/train-models`, branch `main`, MacBook M1 Pro 16 GB

This is the single shared memory of the project. `AGENTS.md`, `CLAUDE.md` and `GEMINI.md` point here.
**Keep it current:** update it after each finished step and each owner decision, then commit and push it.
Do not rely on a chat or on one tool's private memory. Never write secrets, personal details or
private media into it.

## Read next

1. [reports/final/FULL_REPORT_2026-12-27.md](reports/final/FULL_REPORT_2026-12-27.md): status, models, measurements, UI testing.
2. [reports/final/TIMING_AND_QUALITY_2026-12-26.md](reports/final/TIMING_AND_QUALITY_2026-12-26.md): movie quality history.

`PROJECT_STATUS.md`, `REMAINING_TASKS.md`, `KNOWN_ISSUES.md`, `AGENT_TASKS.md`, `FINAL_REPORT.md` and
`DEVELOPMENT_PROGRESS.md` are **older** (2026-12-26 or earlier, partly about Windows). Where they differ,
this file and the two reports win.

## Owner's rules

- Do not modify production Shadow Translator or sibling projects (other folders under `~/Freelance`,
  and their containers such as `shadow-services-*`). Keep the existing visual identity.
- No fake results or placeholders. Never weaken thresholds, delete valid dialogue or raise a percentage
  artificially. Preserve original renders.
- Never commit movies, recordings, weights, datasets, databases or secrets. No force push.
- No full-scale training without authorization. Human listening approval and commercial rights stay
  separate from automated acceptance.
- Ask before downloading files or permanently deleting anything.

## Owner decisions (2026-12-27)

| Topic | Decision |
|---|---|
| Disk cleanup | Done: caches, Ollama models, Android tools, IntelliJ, Xcode data. Only the Xcode app remains (needs the owner's password). |
| Missing `asr-whisper-base` | Download it. **Done.** |
| ALT zh-km data (CC BY 4.0, news) | Yes: register and run a small test training. Label it news, not dialogue. |
| OpenSLR 42 Khmer voice (CC BY-SA 4.0) | Download and accept the publisher's release as consent. The publisher's page itself states nothing about consent; this is the owner's decision. |
| Film rows "Needs Review" | "u can full apply all if good": AI may shorten lines; the result must be labelled AI-edited and unverified. |

## In progress, in order

1. **Translation data: done.** Dataset `alt-zh-km-news` imported (18,093 rows) and validated
   (1,326 `number_lost` flags). Its own `v1` split is all train: train from `alt-zh-km/v1` instead.
   **No rights record was written**: the app's gate requires confirming film dialogue (false for news) and a
   version made of person-reviewed records. So row 03.2 stays Blocked. That is correct.
2. **Translation training test: running** when this was written. Job `0a3870e9c155`, name
   `alt-news-smoke` (the word "smoke" keeps it from completing row 07.1), m2m100 LoRA, 30 steps, CPU.
   Check `GET http://127.0.0.1:8600/jobs/0a3870e9c155`, then record the result here.
3. **Khmer voice data: downloaded**, not imported.
   `data/macos-preview/inputs/openslr42/km_kh_male.zip` (866,086,951 bytes, sha256 `c0ec9c04…2591`,
   2,906 wav files and `km_kh_male/line_index.tsv`, male speakers). Extract, import as a `voice` dataset
   (licence CC-BY-SA-4.0, consent = owner decision above), validate. Row 03.3 also needs a person to
   review records, so it stays Blocked. **Voice training cannot run on this Mac** (needs CUDA): 07.2 stays.
4. **Shorten flagged film lines** in the latest app runs: 30 s `1036b5527d25`, 5 min `3d65b9edb0b3`,
   15 min `cb2d4894e532`. Back up each output folder first. Edit with
   `PATCH /movie/{job}/segments/{id}` `{"km": ..., "editor": "<agent name>"}`, then
   `POST /jobs/{job}/retry`. **Rebuild `api` and `worker` first** (the `editor` field and the
   "AI-edited" label are new code).
5. Run tests, check the dashboard, update reports and this file, commit, push.

## Commands

```bash
docker compose --profile cpu build api worker && docker compose --profile cpu up -d api worker   # never while a job runs
PYTHONPATH=. .venv/bin/python -m pytest -q tests                 # 233 passing on 2026-12-27
docker compose --profile cpu --profile test build test && docker compose --profile test run --rm test
SHADOW_DATA_DIR=./data/macos-preview .venv/bin/python -m desktop.launcher
```

API: `http://127.0.0.1:8600`. App data: `data/macos-preview/`. One queue consumer only: never run the
Docker worker and a native worker together. Helper scripts from earlier sessions are in `scripts/agent/`
(read before running; some take a scratch folder argument).

Codex: `codex exec -s read-only -o out.txt "prompt" < /dev/null`. Antigravity:
`agy --sandbox --print-timeout 10m -p "prompt"` (can hear audio files in its folder).

## State of the product

- Pushed through commit `e165d9a`. Desktop UI tested by real clicks; fixes are committed.
- Best 15-minute video: `data/macos-preview/outputs/spring_15min_best_v5_ai_edited/movie_khmer.mp4`
  (AI-edited text; some Mandarin still audible; no Khmer speaker has checked it).
- Local translation is weak (about 40 of 60 lines correct in a blind AI scoring); prompting did not help.
- Not clicked for real: Import Modern Movie, Browse, dataset import, evaluation, optimization, training.

## Needs the owner

Film dialogue and Khmer recordings reviewed by a person; a modern or longer film; a Khmer speaker to
approve dubs; a Windows computer; the Windows migration archive (`~/Shadow-Migration-20261226/`, not on
this Mac); authorization for any full training run.
