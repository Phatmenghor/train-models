"""Khmer speech synthesis with VoxCPM2, run in its own Python environment."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from shadow import config, registry
from shadow.components.base import Component
from shadow.text import khmer

VOICE_PROFILES = {
    "neutral": {"semitones": 0.0, "label": "Base voice"},
    "lower": {"semitones": -2.5, "label": "Base voice, lowered"},
    "low": {"semitones": -4.0, "label": "Base voice, much lower"},
    "higher": {"semitones": 2.5, "label": "Base voice, raised"},
    "high": {"semitones": 4.0, "label": "Base voice, much higher"},
}


VOXCPM_STYLES = {
    "whisper": "whispering quietly",
    "angry": "angry and upset tone",
    "happy": "happy, smiling tone",
    "surprised": "surprised and amazed tone",
    "sad": "sad, low and slow tone",
    "excited": "excited and energetic",
    "calm": "calm, slow and steady",
    "serious": "serious and clear news-reader tone",
}
VOXCPM_REFERENCE_TEXT = "ថ្ងៃនេះអាកាសធាតុល្អណាស់។ យើងអាចដើរលេងជុំវិញភូមិ ហើយនិយាយគ្នាបន្តិច។"


# Emotions that get their own reference recording. The words direct that recording only, never a film line.
MOODS = {"angry": "tense, angry, raised voice", "excited": "urgent and excited, quick",
         "warm": "warm, soft and gentle"}


def voxcpm_style(emotion: str | None) -> str:
    label = (emotion or "").strip().lower()
    if label == "whispering":
        label = "whisper"
    return VOXCPM_STYLES.get(label, label if label in VOXCPM_STYLES.values() else "")


def voxcpm_description(gender: str, age: str, variant: int) -> str:
    person = {"male": "man", "female": "woman"}.get(gender, "person")
    resonance = ("bright", "warm", "rounded", "light")[variant % 4]
    texture = ("smooth", "airy", "slightly grainy", "clear")[variant // 4 % 4]
    delivery = ("even", "lilting", "crisp", "gentle")[variant // 16 % 4]
    article = "An" if age in ("adult", "older") else "A"
    return f"{article} {age} {person}, {resonance} resonance, {texture} voice, {delivery} delivery"


class VoxCPMVoice(Component):
    """Keep the model in its own venv, with one child per loaded adapter."""

    gpu_capable = False  # Device selection happens inside VoxCPM.
    worker = "voxcpm_worker.py"
    settings: dict = {}  # cfg_value and inference_timesteps, set per job
    peak_memory_mb: float | None = None  # as the worker reports it; its memory is not in this process

    def _python(self) -> str:
        if python := os.environ.get("SHADOW_VOXCPM_PYTHON"):
            return python
        raise RuntimeError("VoxCPM needs SHADOW_VOXCPM_PYTHON set to the interpreter with voxcpm 2.0.3")

    def _load(self):
        python = self._python()
        path = registry.path_of(self.model_id).resolve()
        worker = Path(__file__).with_name(self.worker)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1"}
        env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        try:
            child = subprocess.Popen([python, "-I", "-u", str(worker), str(path), str(self.threads)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                                     env=env)
        except OSError as error:
            raise RuntimeError(f"Cannot start VoxCPM with {python!r}: {error}") from error
        try:
            self._reply(child, "loading model")
        except BaseException:
            self._stop(child)
            raise
        return child

    @staticmethod
    def _reply(child, action: str) -> dict:
        line = child.stdout.readline()
        if not line:
            code = child.poll()
            raise RuntimeError(f"VoxCPM child closed its output while {action} (exit status: {code})")
        try:
            reply = json.loads(line)
        except ValueError as error:
            raise RuntimeError(f"Invalid VoxCPM response while {action}: {line.strip()!r}") from error
        if not isinstance(reply, dict) or not reply.get("ok"):
            detail = reply.get("error", reply) if isinstance(reply, dict) else reply
            raise RuntimeError(f"VoxCPM failed while {action}: {detail}")
        return reply

    @staticmethod
    def _stop(child) -> None:
        try:
            try:
                child.stdin.close()  # EOF is the normal shutdown request.
            except BrokenPipeError:
                pass
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        finally:
            child.stdout.close()

    def unload(self) -> None:
        try:
            if self._model is not None:
                self._stop(self._model)
        finally:
            super().unload()

    def pitch_of(self, profile: dict) -> float:
        return 0.0

    def _generate(self, text: str, target: Path, seed: int, **prompt) -> None:
        child = self.model
        request = {"text": text, "target": str(target.resolve()), "seed": seed, "prompt": prompt,
                   **self.settings}
        try:
            child.stdin.write(json.dumps(request) + "\n")
            child.stdin.flush()
        except OSError as error:
            raise RuntimeError(f"Cannot send speech request to VoxCPM: {error}") from error
        if peak := self._reply(child, "generating speech").get("peak_memory_mb"):
            self.peak_memory_mb = peak

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555,
                   *, description: str = "An adult speaker with a clear, steady voice",
                   reference: Path | None = None, style: str = "", clip: Path | None = None,
                   clip_text: str = "", mood: str = "") -> Path:
        text = khmer.verbalize(text, pronunciations)
        if not text.strip():
            raise ValueError("The text contains nothing this voice can pronounce")
        if clip is not None:  # an authorized recording chosen by the user
            if not clip.is_file():
                raise ValueError(f"The voice reference clip is missing: {clip.name}")
            prompt = {"ref_wav_path": str(clip.resolve())}
            if clip_text.strip():  # with its exact transcript the model also continues from the recording
                prompt.update(prompt_wav_path=str(clip.resolve()), prompt_text=clip_text.strip())
            self._generate(text, target, seed, **prompt)
            return target
        if reference is None:
            design = f"{description}, {style}" if style else description
            self._generate(f"({design}){text}", target, seed)
            return target
        if not reference.is_file():
            reference.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=reference.parent) as staging:
                clip = Path(staging) / "reference.wav"
                self._generate(f"({description}){VOXCPM_REFERENCE_TEXT}", clip, seed)
                if sf.info(clip).frames == 0:
                    raise RuntimeError("VoxCPM generated an empty character reference")
                clip.replace(reference)
        if mood in MOODS:
            reference = self._mood_reference(reference, mood, seed)
        # Delivery comes from the reference audio alone: a written instruction such as "(sad)" can be read aloud.
        self._generate(text, target, seed, prompt_wav_path=str(reference.resolve()), prompt_text=VOXCPM_REFERENCE_TEXT)
        return target


    def _mood_reference(self, neutral: Path, mood: str, seed: int) -> Path:
        """The same voice performing `mood`, designed once by cloning the neutral reference.

        A recording much longer than the neutral one has probably read the instruction aloud: it is not used."""
        target = neutral.with_name(f"{neutral.stem}-{mood}.wav")
        if not target.is_file():
            with TemporaryDirectory(dir=neutral.parent) as staging:
                clip = Path(staging) / "mood.wav"
                self._generate(f"({MOODS[mood]}){VOXCPM_REFERENCE_TEXT}", clip, seed,
                               ref_wav_path=str(neutral.resolve()))
                usable = 0 < sf.info(clip).duration <= sf.info(neutral).duration * 1.45
                if usable:
                    clip.replace(target)
                else:
                    target.write_bytes(neutral.read_bytes())
        return target


class VoxCPM2Voice(VoxCPMVoice):
    """VoxCPM2 4-bit on Apple Silicon (MLX), 48 kHz."""

    worker = "voxcpm_mlx_worker.py"

    def _python(self) -> str:
        python = os.environ.get("SHADOW_MLX_PYTHON") or str(mlx_python())
        if Path(python).is_file():
            return python
        raise RuntimeError("VoxCPM2 is not installed: see 'Install VoxCPM2' in docs/ALL_IN_ONE.md")


def mlx_python() -> Path:
    return config.ROOT / "data" / "experiments" / "voices" / "venv-mlx" / "bin" / "python"
