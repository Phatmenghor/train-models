"""Five character voices through the real synthesis stage, with a table and a test reel.

Run with SHADOW_DATA pointing at the app's data folder.
"""
import json
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

from shadow import config, pipeline, pitch, registry

OUT = config.ROOT / "data" / "experiments" / "voices" / "five_characters"
CAST = {  # speaker: (label, gender, age, voice description)
    "S1": ("boy", "male", "child", "A little boy of eight, high pitched bright energetic child voice"),
    "S2": ("girl", "female", "child", "A little girl of seven, high light playful child voice"),
    "S3": ("man", "male", "adult", "An adult man, deep firm natural voice"),
    "S4": ("woman", "female", "adult", "A young woman, clear warm voice"),
    "S5": ("parent", "female", "older", "An elderly mother, low calm mature authoritative voice"),
}
LINES = [  # speaker, emotion, seconds available, Khmer
    ("S1", "neutral", 3.5, "ថ្ងៃនេះខ្ញុំចង់ទៅលេងបាល់។"),
    ("S1", "excited", 3.5, "ម៉ាក់! មើលខ្ញុំរត់លឿនប៉ុណ្ណា!"),
    ("S2", "happy", 3.0, "ផ្កានេះស្អាតណាស់!"),
    ("S2", "sad", 3.5, "ខ្ញុំរកតុក្កតារបស់ខ្ញុំមិនឃើញទេ។"),
    ("S3", "neutral", 3.5, "យើងត្រូវចេញដំណើរមុនងងឹត។"),
    ("S3", "angry", 4.0, "ខ្ញុំបាននិយាយហើយថា កុំទៅទីនោះ!"),
    ("S4", "neutral", 3.5, "បាយឆ្អិនហើយ មកញ៉ាំទាំងអស់គ្នា។"),
    ("S4", "happy", 4.0, "ខ្ញុំរីករាយណាស់ដែលបានជួបអ្នកម្ដងទៀត។"),
    ("S5", "calm", 4.5, "កូនអើយ ពេលទៅឆ្ងាយ ត្រូវចេះមើលថែខ្លួន។"),
    ("S5", "sad", 3.5, "ម៉ាក់បារម្ភពីកូនណាស់។"),
]
TAG_WORDS = re.compile(r"\b(tone|slow and|steady|smiling|energetic|surprised|whisper\w*|news.?reader|calm|upset)\b", re.I)
GAP = 0.6


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "work"
    work.mkdir(exist_ok=True)
    segments, start = [], 0.3
    for number, (speaker, emotion, seconds, khmer) in enumerate(LINES, 1):
        segments.append({"id": number, "start": round(start, 2), "end": round(start + seconds, 2), "zh": "",
                         "km": khmer, "speaker": speaker, "emotion": emotion})
        start += seconds + GAP
    speakers = {key: {"name": label, "voice": "neutral", "gender": gender, "age": age, "description": text}
                for key, (label, gender, age, text) in CAST.items()}
    context = SimpleNamespace(directory=work, check=lambda: None, progress=lambda *a: None,
                              log=lambda message, *a: print(message, flush=True))
    source = next(config.INPUTS.glob("*.mp4"))
    run = pipeline.Run(context, {"input": source.relative_to(config.DATA).as_posix(),
                                 "models": {"voice": "tts-voxcpm2"}})
    run.save_segments(segments)
    pipeline.write_json(run.path("speakers.json"), speakers)

    began = time.monotonic()
    result = pipeline.synthesize(run)
    total = time.monotonic() - began
    segments = run.segments()
    starts = [when for when, _ in pipeline.schedule(segments)]

    from faster_whisper import WhisperModel

    listener = WhisperModel(str(registry.path_of("asr-whisper-small")), compute_type="int8")
    length = segments[-1]["end"] + 1.0
    rate = 48000
    reel = np.zeros(int(length * rate), dtype="float32")
    heard = {}
    for segment, when in zip(segments, starts):
        data, clip_rate = sf.read(work / segment["audio"]["file"], dtype="float32")
        if clip_rate != rate:
            data = np.interp(np.arange(0, len(data), clip_rate / rate), np.arange(len(data)), data).astype("float32")
        data = data * (0.7 / max(float(np.abs(data).max()), 1e-6))
        offset = int(when * rate)
        piece = data[: len(reel) - offset]
        reel[offset:offset + len(piece)] += piece
        words = " ".join(s.text for s in listener.transcribe(data[::3], language="en", beam_size=3,
                                                             condition_on_previous_text=False)[0])
        heard[segment["id"]] = (data, TAG_WORDS.findall(words))
    sf.write(OUT / "reel.wav", reel, rate)

    rows = []
    for key, (label, *_) in CAST.items():
        mine = [(s, when) for s, when in zip(segments, starts) if s["speaker"] == key]
        sample = np.concatenate([np.concatenate([heard[s["id"]][0], np.zeros(rate // 2, "float32")]) for s, _ in mine])
        path = OUT / f"{label}.wav"
        sf.write(path, sample, rate)
        audio = sum(s["audio"]["natural_seconds"] for s, _ in mine)
        generated = sum(s["audio"]["generation_seconds"] for s, _ in mine)
        median = pitch.median_pitch(sample[::3], rate // 3) if hasattr(pitch, "median_pitch") else None
        rows.append({"character": label, "audio_s": round(audio, 1), "generation_s": round(generated, 1),
                     "rtf": round(generated / audio, 2),
                     "overrun": sum(s["audio"]["overrun_seconds"] > 0.25 for s, _ in mine),
                     "late": sum(when - s["start"] > 0.05 for s, when in mine),
                     "tags_heard": sum(len(heard[s["id"]][1]) for s, _ in mine),
                     "pitch_hz": round(median) if median else None, "file": str(path)})

    app = QGuiApplication.instance() or QGuiApplication(["x", "-platform", "offscreen"])
    listing, shown = [], 0.0
    for index, segment in enumerate(segments):
        label = CAST[segment["speaker"]][0]
        image = QImage(1280, 720, QImage.Format_RGB32)
        image.fill(QColor("#0d0f25"))
        painter = QPainter(image)
        for size, colour, box, text in ((64, "#38e8ff", QRect(0, 170, 1280, 100), label.upper()),
                                        (30, "#8ea3c8", QRect(0, 280, 1280, 50), segment["emotion"]),
                                        (44, "#eaf2ff", QRect(60, 390, 1160, 180), segment["km"])):
            font = QFont("Khmer Sangam MN")
            font.setPixelSize(size)
            painter.setFont(font)
            painter.setPen(QColor(colour))
            painter.drawText(box, Qt.AlignCenter | Qt.TextWordWrap, text)
        painter.end()
        card = work / f"card{index:02d}.png"
        image.save(str(card))
        until = segments[index + 1]["start"] if index + 1 < len(segments) else length
        listing.append(f"file '{card.name}'\nduration {until - shown:.3f}\n")
        shown = until
    listing.append(f"file 'card{len(segments) - 1:02d}.png'\n")
    (work / "cards.txt").write_text("".join(listing))
    video = OUT / "test_5voices_khmer.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "cards.txt"),
                    "-i", str(OUT / "reel.wav"), "-vf", "fps=25", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-t", f"{length:.2f}", str(video)], check=True)
    print("TABLE " + json.dumps({"rows": rows, "video": str(video), "total_s": round(total, 1),
                                 "stage": {k: result[k] for k in ("generation_seconds", "speech_seconds", "rtf",
                                                                  "failed_segments")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
