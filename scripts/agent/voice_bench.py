#!/usr/bin/env python3
"""Say the same Khmer lines with each voice engine and record speed and memory, for listening side by side.

Usage: SHADOW_DATA=... SHADOW_VOXCPM_PYTHON=... voice_bench.py <output folder> [engine ...]
Each engine gets a folder of WAVs and a list.jsonl for khmer_asr_check.py; results go to bench.json.
The lines are written for this test; they are not taken from any film.
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

from shadow.components import create

# (name, character, emotion, text)
LINES = [
    ("greet_man", "older_man", "", "បងមកដល់ហើយ អញ្ជើញចូលក្នុងផ្ទះសិន។"),
    ("greet_woman", "young_woman", "happy", "អូ! ខានជួបគ្នាយូរហើយ សុខសប្បាយទេ?"),
    ("second_man", "young_man", "", "ខ្ញុំគ្រាន់តែឆ្លងកាត់ ក៏ចូលមកលេងបន្តិច។"),
    ("angry", "young_man", "angry", "ម៉េចបានជាឯងមិនប្រាប់ខ្ញុំ? ខ្ញុំរង់ចាំពេញមួយយប់!"),
    ("sad", "young_woman", "sad", "ខ្ញុំអត់ដឹងថាត្រូវធ្វើម៉េចទៀតទេ។"),
    ("whisper", "young_woman", "whisper", "និយាយតិចៗ គេកំពុងដេកលក់ហើយ។"),
    ("fast", "young_man", "excited", "លឿនឡើង! រថភ្លើងជិតចេញហើយ យើងទៅមិនទាន់ទេ!"),
    ("romantic", "young_woman", "", "អូននឹងរង់ចាំបង ទោះយូរប៉ុណ្ណាក៏ដោយ។"),
    ("historical", "older_man", "serious", "ទូលបង្គំសូមថ្វាយបង្គំ ព្រះអង្គទ្រង់ជ្រាបចុះ។"),
    ("modern", "young_man", "calm", "ថ្ងៃស្អែកខ្ញុំទៅធ្វើការប្រាំពីរព្រឹក ចាំផ្ញើសារមក។"),
]
CHARACTERS = {"older_man": "An older man, deep warm voice, slow and kind",
              "young_man": "A young man, clear firm voice",
              "young_woman": "A young woman, soft clear voice"}
# The VITS voices have no characters of their own; men are the male checkpoint where one exists.
ENGINES = {"voxcpm2": "tts-khm-voxcpm2", "voxpocket": "tts-khm-voxpocket", "vits-female": "tts-khm-female-vits",
           "vits-male": "tts-khm-male-vits", "mms": "tts-mms-khm"}


def bench(engine: str, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    clips, spoken, seconds = [], 0.0, []
    with create(ENGINES[engine]) as voice:
        loaded = None
        for name, character, emotion, text in LINES:
            target = folder / f"{name}.wav"
            options = {}
            if engine.startswith("vox"):
                from shadow.components.voice import voxcpm_style

                options = {"description": CHARACTERS[character], "style": voxcpm_style(emotion),
                           "seed": 1000 + list(CHARACTERS).index(character),
                           "reference": folder / "references" / f"{character}.wav"}
            began = time.monotonic()
            voice.synthesize(text, target, **options)
            loaded = loaded or began - started
            seconds.append(time.monotonic() - began)
            spoken += sf.info(str(target)).duration
            clips.append({"audio": target.name, "text": text})
    (folder / "list.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clips),
                                       encoding="utf-8")
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return {"load_seconds": round(loaded, 1), "speech_seconds": round(spoken, 1),
            "work_seconds": round(sum(seconds), 1), "times_real_time": round(spoken / max(sum(seconds), 1e-6), 2),
            "peak_rss_gb": round(peak / (1 if sys.platform == "darwin" else 1 / 1024) / 2**30, 2)}


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 3 and sys.argv[2] in ENGINES:
        print(json.dumps(bench(sys.argv[2], output / sys.argv[2])))
        raise SystemExit
    results = {}
    for engine in sys.argv[2:] or ENGINES:  # one process each, so peak memory is per engine
        run = subprocess.run([sys.executable, __file__, str(output), engine], capture_output=True, text=True)
        results[engine] = (json.loads(run.stdout.splitlines()[-1]) if run.returncode == 0
                           else {"error": run.stderr.strip()[-600:]})
        print(engine, results[engine], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
