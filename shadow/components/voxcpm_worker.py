"""Standalone JSON-lines worker, run with the dedicated VoxCPM interpreter."""
import json
import os
import random
import sys
import traceback
from pathlib import Path


def main():
    # Reserve stdout for the protocol, including when native libraries write logs.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(**fields):
        print(json.dumps(fields), file=output)

    try:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch is imported
        import numpy as np
        import soundfile as sf
        import torch
        from voxcpm.core import VoxCPM

        path = Path(sys.argv[1])
        if not path.is_dir():
            raise ValueError(f"Expected a local model directory, got {path}")
        torch.set_num_threads(int(sys.argv[2]))
        # torch.compile needs CUDA; on MPS or CPU it raises or looks for Triton.
        model = VoxCPM.from_pretrained(hf_model_id=str(path), load_denoiser=False,
                                       optimize=torch.cuda.is_available())
    except Exception as error:
        traceback.print_exc()
        reply(error=f"{type(error).__name__}: {error}")
        return

    reply(ok=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            seed = request["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            prompt = dict(request.get("prompt", {}))
            if "ref_wav_path" in prompt:
                prompt["reference_wav_path"] = prompt.pop("ref_wav_path")
            wave = model.generate(text=request["text"], cfg_value=2.0, inference_timesteps=10, **prompt)
            sf.write(request["target"], wave, model.tts_model.sample_rate, subtype="PCM_16")
            reply(ok=True)
        except Exception as error:
            traceback.print_exc()
            reply(error=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
