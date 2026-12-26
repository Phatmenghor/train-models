#!/usr/bin/env bash
# Startup on a rented or notebook GPU machine that already has a CUDA build of torch.
# Usage: scripts/gpu/setup.sh [--qlora]
set -euo pipefail
cd "$(dirname "$0")/../.."
python -m pip install transformers peft accelerate sentencepiece sacrebleu safetensors pydantic pyyaml psutil \
    huggingface_hub ctranslate2 soundfile faster-whisper jiwer opencc-python-reimplemented
if [[ "${1:-}" == "--qlora" ]]; then python -m pip install bitsandbytes; fi
python scripts/gpu/env_check.py
