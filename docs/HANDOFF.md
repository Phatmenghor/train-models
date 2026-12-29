# Continue on another computer

State: 2026-12-25. Read [TRAINING_READINESS.md](TRAINING_READINESS.md) for what works and what does not.

## What Git does not carry
Everything under `data/` and `.env`. The database (jobs, datasets, approvals) is a Docker volume, so
copying `data/` alone is not enough.

**On the old computer**
```powershell
.\scripts\shadow.ps1 start
.\scripts\shadow.ps1 backup
```
Copy the newest `data\backups\shadow-backup-*.zip` (database, datasets, checkpoints, reports; several GB).
Also copy `data\inputs` (test clips) and, if wanted, `data\outputs`. Models re-download.

## On the new computer
Needed: Git and Docker Desktop (NVIDIA driver too for GPU work).
```powershell
git clone https://github.com/Phatmenghor/train-models.git shadow-translate
cd shadow-translate
.\scripts\shadow.ps1 setup
.\scripts\shadow.ps1 start
.\scripts\shadow.ps1 health
```
Restore (put the zip in `data\backups` first):
```powershell
.\scripts\shadow.ps1 restore <backup-file-name>.zip
```
Models:
```powershell
.\scripts\shadow.ps1 cli models download asr-whisper-small mt-hymt2-1.8b-gguf mt-m2m100-418m-base tts-mms-khm spk-diarization sep-spleeter
```
Tests:
```powershell
docker compose --profile test build
```
```powershell
.\scripts\shadow.ps1 test
```
With an NVIDIA GPU add `-Gpu` to `setup`, `start` and `cli`. On a fast network, leave `APT_MIRROR` empty;
if Debian downloads crawl, set a nearby mirror in `.env`.

## Next steps, in order
1. Collect or commission authorised Chinese-Khmer movie dialogue pairs and consented Khmer recordings.
   This is the main blocker; nothing public is large and clearly licensed.
2. Decide whether the product must be commercial. NLLB and the MMS voice are non-commercial.
3. Have a Khmer speaker rate translations and the voice (Evaluation page).
4. On a GPU: run `notebooks/` or `scripts/gpu/`, starting with a short LoRA run on M2M100 418M.
5. Benchmark Hy-MT2 1.8B (Apache-2.0) as a teacher or replacement; it has never been run here.
6. Try the desktop app on Windows: `.\scripts\shadow.ps1 ui` (needs Python on the host; untested there).

## For an AI assistant picking this up
Start with this file, `TRAINING_READINESS.md`, `CONTRACTS.md`. Rules from the owner: this is a lab, not
the Shadow Translator app, and must not modify it; no full-scale training, GPU purchase or paid service
without explicit approval; only licensed data and consented voices; report only measured results.
