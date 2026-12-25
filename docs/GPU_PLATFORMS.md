# GPU platforms

Notebooks and scripts run the same `shadow` code. None has been executed on a GPU yet.
Quotas and prices change: read the current ones on the provider's pages. No keep-alive tricks.

## Kaggle (`notebooks/kaggle_translation.ipynb`, `kaggle_voice.ipynb`)

Attach three inputs: the project source, your dataset, and (from the second session) the previous output.
Only `/kaggle/working` is kept, and only through **Save Version**; restore happens in the first cell.
Weekly GPU quota and session length are limited, hence `max_runtime_minutes`.

## Colab (`notebooks/colab_translation.ipynb`, `colab_voice.ipynb`)

Source, dataset and `SHADOW_DATA` live on Google Drive, so checkpoints survive a disconnect. Free sessions
have no guaranteed duration or GPU type. Keep enough free Drive space: a full-training checkpoint of a
600M-parameter model with optimizer state is several GB (LoRA checkpoints are much smaller).

## Your own or a rented GPU (`scripts/gpu/`)

Requires Linux with a CUDA build of torch. Renting one is your decision; set `platform: paid` and
`allow_paid_gpu: true`.

```bash
export SHADOW_DATA=/workspace/data
scripts/gpu/setup.sh            # --qlora adds bitsandbytes
python scripts/gpu/env_check.py
scripts/gpu/train.sh config.yaml        # resume.sh is the same command
scripts/gpu/checkpoints.sh upload   <run> user@host:/backup     # rsync over your SSH key
scripts/gpu/checkpoints.sh download <run> user@host:/backup
scripts/gpu/export.sh <run>             # model + report + sha256
scripts/gpu/setup_vits_recipe.sh /workspace/vits                # voice only
```
Back up checkpoints before stopping a rented machine; its disk may be deleted with it.
