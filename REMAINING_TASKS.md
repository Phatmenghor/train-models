# Remaining Tasks

Shadow AI Studio · 2026-12-26 · Post-macOS migration

Open Review Results, select a line, compare both tracks and correct the Khmer or speaker. Save the line before regenerating. Choose a voice override to recast a speaker. Obtain reviewed Mandarin–Khmer dialogue and explicitly authorized Khmer recordings before commercial training. Preserve originals and independent holdouts. Check the queue before any restart.

## In order

1. **Transfer and restore Windows private state**: Copy `SHA256SUMS`, `Shadow-state.zip`, and `Shadow-datasets.zip` from Windows `C:/developer/Shadow-Migration-20261226/` to `~/Shadow-Migration-20261226/`. Stop the preview stack (`docker compose --project-name shadow-ai-studio-macos-preview --profile '*' down`), switch `.env` to `COMPOSE_PROJECT_NAME=shadow-ai-studio` and `SHADOW_DATA_DIR=./data`, and run `python3.12 scripts/restore_windows.py --check && python3.12 scripts/restore_windows.py`.
2. **Transfer Windows movie assets & audit flagged lines**: Copy the relevant `data/outputs/`, `data/jobs/`, and `data/inputs/test_media/` folders for `9585bd89c66e` (lines 22, 26, 72, 165, 201) and `a1073f22e975` (lines 1, 8, 9, 56). Audit with a Khmer speaker, save line/speaker corrections, regenerate only affected lines, and preserve both original and edited outputs.
3. **Evaluate on longer authorized material**: Test on longer licensed/authorized modern narrative media. Keep raw model-only scores and editorial scores separate, and preserve independent holdout splits.
4. **Training authorization**: Collect commercial license and speaker consent attestations before any full-scale training or model promotion. Transfer `data/checkpoints/recovery-lora/` if resuming the Windows LoRA smoke run.
