"""Offline ASR evaluation on a shared Mandarin FLEURS holdout."""
import json
import time
from pathlib import Path
import soundfile as sf
from shadow import config
from shadow.components import create
from shadow.evaluation.metrics import character_error_rate


def main():
    root = config.DATASETS / "fleurs-cmn-smoke/v1"
    records = [json.loads(line) for line in (root / "test.jsonl").read_text().splitlines()]
    duration = sum(sf.info(root / row["audio"]).duration for row in records)
    for model in ("asr-whisper-base", "asr-whisper-small", "asr-whisper-large-v3-turbo"):
        out = Path("reports/recovery") / (model + ".json")
        if out.exists():
            continue
        with create(model, device="cuda", compute_type="int8_float16") as asr:
            start = time.perf_counter()
            outputs = ["".join(s["zh"] for s in asr.transcribe(root / row["audio"], beam_size=2))
                       for row in records]
            seconds = time.perf_counter() - start
            result = dict(model=model, seconds=seconds, load=asr.load_seconds, device=asr.device,
                          cer=character_error_rate(outputs, [row["text"] for row in records]),
                          rtf=seconds/duration, duration=duration, outputs=outputs)
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            print(model, result["cer"], result["rtf"])


if __name__ == "__main__":
    main()
