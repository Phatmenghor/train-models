"""Standalone JSON-lines worker for VoxCPM2 on Apple Silicon (MLX), run with its own interpreter."""
import json
import os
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
        import mlx.core as mx
        import numpy as np
        import soundfile as sf
        from mlx_audio.tts.utils import load_model

        path = Path(sys.argv[1])
        if not path.is_dir():
            raise ValueError(f"Expected a local model directory, got {path}")
        model = load_model(path)
    except Exception as error:
        traceback.print_exc()
        reply(error=f"{type(error).__name__}: {error}")
        return

    reply(ok=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            mx.random.seed(request["seed"])
            prompt = request.get("prompt", {})
            options = {"cfg_value": float(request.get("cfg_value", 2.0)),
                       "inference_timesteps": int(request.get("inference_timesteps", 10))}
            if clip := prompt.get("prompt_wav_path"):
                options.update(prompt_audio=clip, prompt_text=prompt["prompt_text"])
            if clip := prompt.get("ref_wav_path"):
                options["ref_audio"] = clip
            parts = list(model.generate(text=request["text"], **options))
            wave = np.concatenate([np.asarray(part.audio, dtype="float32").reshape(-1) for part in parts])
            sf.write(request["target"], np.clip(wave, -1.0, 1.0), parts[0].sample_rate, subtype="PCM_16")
            reply(ok=True)
        except Exception as error:
            traceback.print_exc()
            reply(error=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
