"""Standalone JSON-lines worker for Whisper on the Apple GPU (MLX), run with its own interpreter."""
import json
import os
import sys
import traceback


def main():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(**fields):
        print(json.dumps(fields), file=output)

    try:
        import mlx.core as mx
        import mlx_whisper
        import numpy as np
        from mlx_whisper.transcribe import ModelHolder

        path = sys.argv[1]
        ModelHolder.get_model(path, mx.float16)  # loaded once, reused by every transcribe call
    except Exception as error:
        traceback.print_exc()
        reply(error=f"{type(error).__name__}: {error}")
        return

    reply(ok=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            result = mlx_whisper.transcribe(np.load(request["audio"]), path_or_hf_repo=path, **request["options"])
            reply(ok=True, segments=[{
                **{key: float(s[key]) for key in ("start", "end", "avg_logprob", "no_speech_prob",
                                                  "compression_ratio")},
                "text": s["text"],
                "words": [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"]),
                           "probability": float(w["probability"])} for w in s.get("words", [])],
            } for s in result["segments"]])
        except Exception as error:
            traceback.print_exc()
            reply(error=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
