# Private migration guide

Windows source is C:/developer/train-models. Copy the following from C:/developer/Shadow-Migration-20261226 to ~/Shadow-Migration-20261226 over a private encrypted channel. The ZIPs themselves are unencrypted. Keep outside Git.

- SHA256SUMS and Shadow-state.zip (required). Includes a consistent SQLite backup, inventory.json, before-shutdown.json, job and output metadata, speaker maps, evaluation files, subtitles, checkpoint metadata, source catalogs and private reports. Both editorial JSON files contain 83 corrections in total. fixture-drafts.json supplies extra short-clip overrides. The archived retime script is the original private version. Use the Git version after restoring its JSON.
- Shadow-datasets.zip restores eight version folders. The standalone shadow.sqlite3 and inventory.json are convenient duplicates. For the instructions below copy all five files. If transferring only the required pair, extract the two duplicates from Shadow-state.zip into the transfer folder and omit the datasets step.
- Keep binary models, input media, audio, movies and full training checkpoints separate. No Windows .env or virtual environment is required.

## Restore once to a fresh Mac checkout

Run setup in [Mac setup](MACOS_SETUP.md) first. Stay in the checkout. No other Shadow Compose installation or existing db volume should be in use. Check the output of each step and stop on errors.

```sh
export GPU=0
M="$HOME/Shadow-Migration-20261226"
(cd "$M" && shasum -a 256 -c SHA256SUMS)
unzip -n "$M/Shadow-state.zip" 'data/*' 'reports/recovery/*'
unzip -n "$M/Shadow-datasets.zip"
docker compose --profile cpu run --rm --no-deps -T api python -c '
import pathlib, sqlite3, sys, shutil
p = pathlib.Path("/data/db/shadow.sqlite3")
p.parent.mkdir(parents=True, exist_ok=True)
if any(p.parent.glob("shadow.sqlite3*")):
    sys.exit("Existing SQLite files found. Stop and inspect the volume.")
with p.open("xb") as f:
    shutil.copyfileobj(sys.stdin.buffer, f)
db = sqlite3.connect(p)
assert db.execute("pragma integrity_check").fetchone() == ("ok",)
print(db.execute("select status,count(*) from jobs group by status").fetchall())
' < "$M/shadow.sqlite3"
```

For a minimal transfer substitute these commands for the checksum line above and skip the datasets unzip.

```sh
(cd "$M" && grep '  Shadow-state.zip$' SHA256SUMS | shasum -a 256 -c - && unzip -n Shadow-state.zip inventory.json shadow.sqlite3)
```

Expect 39 completed, 4 cancelled and 2 failed. Never restore data/cache/recovery-db.sqlite3, an isolated experiment. The live DB is in a named volume mounted over /data/db. Copying a database to the host bind directory alone will not restore it. Keep the Windows volume unchanged.

## Select only the assets needed

1. Copy complete revision folders from Windows at the identical relative paths listed in MODEL_REGISTRY.md, including shadow_manifest.json. The 13 verified models total 8,418,626,509 manifest bytes. inventory.json lists individual files, SHA-256, repository revisions, adapters, declared licenses and download commands. The source catalog shadow/datasets/sources.yaml records available upstream provenance. Local dataset versions and manifest hashes identify the restored snapshots. Preserve data/inputs/sources separately if raw imports are needed.
2. For playback copy the desired data/outputs subfolders including MP4s and data/inputs/test_media including clips. Compare movie digests with project_status.json. For resume copy the entire corresponding data/jobs/<id> including WAVs and intermediate files. Transfer data/checkpoints/recovery-lora separately for training work. Missing media, weights and datasets may still appear in restored metadata. Check each path before use.
3. Start the CPU services and verify the lite set. Run the download line only if files are missing and network access is intended.

```sh
sh scripts/shadow.sh start
sh scripts/shadow.sh health
sh scripts/shadow.sh cli models download asr-whisper-small mt-nllb-600m tts-mms-khm spk-diarization
sh scripts/shadow.sh cli models verify asr-whisper-small mt-nllb-600m tts-mms-khm spk-diarization
```

For dual voice add sep-spleeter, tts-khm-female-vits and tts-khm-male-vits to both commands and choose performance when memory permits. Do not assume usage rights from a successful download. Launch with `sh scripts/shadow.sh ui`. Read NEXT_AGENT_HANDOVER.md before resuming development.
