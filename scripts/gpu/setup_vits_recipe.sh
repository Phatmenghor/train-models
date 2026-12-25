#!/usr/bin/env bash
# Fetch the external VITS fine-tuning recipe at the reviewed commit, install its dependencies in a separate
# environment, and build the MMS Khmer training checkpoint (generator + discriminator).
# Needs git, a C compiler, network access and a CUDA torch in the system Python. MMS weights: CC BY-NC 4.0.
# Usage: SHADOW_DATA=/path scripts/gpu/setup_vits_recipe.sh <work-folder>
set -euo pipefail
: "${SHADOW_DATA:?Set SHADOW_DATA to the data folder}"
work=$(realpath -m "$1")
repo="$work/finetune-hf-vits"
venv="$work/venv"
commit=6f3f51f4d667f5c3eef89484d151ffd39d2c2b89   # must match shadow/training/voice.py
checkpoint="$SHADOW_DATA/models/mms-tts-khm-train"
mkdir -p "$work"
[[ -d $repo/.git ]] || git clone https://github.com/ylacombe/finetune-hf-vits "$repo"
git -C "$repo" checkout --quiet "$commit"
[[ -d $venv ]] || python -m venv --system-site-packages "$venv"
# The recipe predates transformers 5 and datasets 4; keep it in the versions its APIs exist in.
"$venv/bin/pip" install "transformers>=4.38,<4.47" "datasets[audio]>=2.14.7,<3.7" "accelerate>=0.24.1,<2" \
    "Cython" matplotlib tensorboard soundfile scipy pydantic pyyaml psutil
(cd "$repo/monotonic_align" && mkdir -p monotonic_align && "$venv/bin/python" setup.py build_ext --inplace)
if [[ ! -f $checkpoint/config.json ]]; then
  (cd "$repo" && "$venv/bin/python" convert_original_discriminator_checkpoint.py --language_code khm \
      --pytorch_dump_folder_path "$checkpoint")
fi
echo "Recipe ready. Before training run:"
echo "  export SHADOW_VITS_RECIPE=$repo SHADOW_VITS_PYTHON=$venv/bin/python"
echo "and use base_model: models/mms-tts-khm-train"
