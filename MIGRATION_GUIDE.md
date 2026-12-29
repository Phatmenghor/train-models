# Private Windows migration

The Windows checkout was `C:/developer/shadow-translate`. Transfer these files from
`C:/developer/Shadow-Migration-20261226` to `~/Shadow-Migration-20261226/` over a
private encrypted channel. The ZIPs are unencrypted. Keep them outside Git.

| File | What it supplies |
| --- | --- |
| `SHA256SUMS` | Required checksum manifest for the archives |
| `Shadow-state.zip` | Required original `shadow.sqlite3`, inventory, shutdown state, speaker maps, job and output metadata, evaluations, subtitles, and two editorial files containing 83 corrections |
| `Shadow-datasets.zip` | Required to restore the eight dataset versions |
| `inventory.json` and `shadow.sqlite3` | Optional standalone duplicates of files inside `Shadow-state.zip` |

The state archive also includes private recovery reports and extra short-clip
drafts in `reports/recovery/fixture-drafts.json`. The installer uses the original
database at the root of the verified state archive. Keep the isolated
`data/cache/recovery-db.sqlite3` with the Windows experiment.

## Validate the transfer

Run from the macOS checkout using native Python 3.12.

```sh
python3.12 scripts/restore_windows.py --check
```

The check verifies the supplied archive SHA-256 digests, SQLite integrity, exactly
39 completed jobs, four cancelled jobs, two failed jobs, zero active jobs, and
both editorial files with 18 and 65 drafts. When the dataset archive is present,
the check matches all eight versions to the Windows handover and verifies their
manifest file hashes. The dataset archive can arrive separately. To read the
model inventory without unpacking the archive into the checkout, run
`unzip -p ~/Shadow-Migration-20261226/Shadow-state.zip inventory.json` after validation.

## Restore into the original project

If the Mac is running the fresh preview, quit the desktop application, allow
any preview jobs to finish, and stop that Compose project. The preview volume
and host files are retained.

```sh
docker compose --project-name shadow-ai-studio-macos-preview --profile '*' down
```

In the local `.env`, set `COMPOSE_PROJECT_NAME=shadow-ai-studio` and
`SHADOW_DATA_DIR=./data`. Leave the profile at `lite`, the worker limit at
`5g`, and the CUDA worker stopped. Build the CPU images if needed, then run the
restore **before starting the API or worker**.

```sh
python3.12 scripts/restore_windows.py
```

The installer refuses an active project or any existing files in
`shadow-ai-studio_db`. If this volume already contains a database, choose a
fresh Compose project name and matching separate data directory. Update
`.env` and pass the same name with `--project-name`. The script copies missing
host files exclusively, preserves existing files, and installs SQLite only
after verifying the database stream inside the volume. Keep the desktop closed
and services stopped until the restore has finished. Use the original Windows bundle for any retry
after a partial copy. If datasets arrive after the database has been restored,
verify their checksum and merge only the missing `data/datasets` files while
services are stopped.

## Transfer binary assets as needed

- Models require complete revision folders under `data/models/`, including
  `shadow_manifest.json`. [Model registry](MODEL_REGISTRY.md) lists the exact
  Windows revisions. `inventory.json` contains per-file hashes. The 13 verified
  Windows models total 8,418,626,509 bytes. Copy only needed revisions.
- Copy desired `data/outputs/` job directories for playback and the corresponding
  clips under `data/inputs/test_media/`. Keep both numbered editorial renders
  and their original versions. [Windows status JSON](project_status.json) records
  exact output paths and SHA-256 digests.
- Resume requires the complete matching `data/jobs/<id>/`, with intermediate
  WAV files and stage checkpoints. Raw dataset imports, when needed, are under
  `data/inputs/sources/`. The Windows training checkpoint
  `data/checkpoints/recovery-lora/` has a separate binary transfer requirement.

Follow [Mac setup](MACOS_SETUP.md) to start the CPU backend and verify the lite
models. Verify restored model manifests and movie digests before inference and
playback. Some restored records can reference binary files that still need to
be copied. See [handover](NEXT_AGENT_HANDOVER.md) and
[known issues](KNOWN_ISSUES.md) for the open review items.
