"""Khmer speech synthesis with VITS or a separate VoxCPM runtime."""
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


class VitsVoice(Component):
    def _load(self):
        import torch
        from transformers import AutoTokenizer, VitsModel

        torch.set_num_threads(self.threads)
        path = str(registry.path_of(self.model_id))
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return VitsModel.from_pretrained(path, local_files_only=True).to(self.device).eval()

    def pitch_of(self, profile: dict) -> float:
        name = profile.get("voice", "neutral")
        if name not in VOICE_PROFILES:
            raise ValueError(f"Unknown voice profile {name!r}. Choose one of {sorted(VOICE_PROFILES)}")
        return VOICE_PROFILES[name]["semitones"]

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        """Write mono WAV. The fixed seed keeps regeneration reproducible."""
        import torch

        model = self.model
        pieces = khmer.split_long(khmer.verbalize(text, pronunciations))
        rate = model.config.sampling_rate
        audio = []
        for piece in pieces:
            inputs = self.tokenizer(piece, return_tensors="pt").to(self.device)
            if inputs["input_ids"].shape[1] == 0:
                continue  # nothing the model can pronounce (punctuation or foreign script only)
            torch.manual_seed(seed)
            with torch.inference_mode():
                audio.append(model(**inputs).waveform[0].cpu().numpy())
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target


class GraphemeVitsVoice(VitsVoice):
    """A VITS voice exported to ONNX with a character vocabulary (tts_meta.json). CPU only here."""

    gpu_capable = False

    def _load(self):
        import onnxruntime

        root = registry.path_of(self.model_id)
        meta = json.loads((root / "tts_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.ids = {character: index for index, character in enumerate(meta["vocab"])}
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        model = root / registry.get(self.model_id)["meta"]["model_files"]["onnx"]
        return onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def tokens(self, text: str) -> list[int]:
        found = [self.ids[c] for c in text if c in self.ids]
        if not found or not self.meta.get("add_blank"):
            return found
        blank = self.ids[self.meta["blank"]]
        output = [blank]
        for value in found:
            output += [value, blank]
        return output

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        import onnxruntime

        onnxruntime.set_seed(seed)  # must precede session creation to have an effect
        session = self.model
        rate = self.meta["sample_rate"]
        audio = []
        for piece in khmer.split_long(khmer.verbalize(text, pronunciations)):
            ids = self.tokens(piece)
            if not ids:
                continue
            x = np.array([ids], dtype=np.int64)
            wave = session.run(None, {"x": x, "x_lengths": np.array([x.shape[1]], dtype=np.int64)})[0]
            audio.append(np.clip(np.asarray(wave, dtype="float32").reshape(-1), -1, 1))
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target


class VitsOnnxVoice(VitsVoice):
    """A Hugging Face VITS checkpoint exported to ONNX (`model.onnx` + tokenizer + `config.json`)."""

    gpu_capable = False

    def _load(self):
        import onnxruntime
        from transformers import AutoTokenizer

        root = registry.path_of(self.model_id)
        config_data = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.sampling_rate = int(config_data.get("sampling_rate", 16_000))
        self.tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        onnx_name = registry.get(self.model_id)["meta"].get("model_files", {}).get("onnx", "model.onnx")
        return onnxruntime.InferenceSession(str(root / onnx_name), options, providers=["CPUExecutionProvider"])

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555) -> Path:
        """Write mono WAV using the ONNX-exported VITS checkpoint."""
        session = self.model
        pieces = khmer.split_long(khmer.verbalize(text, pronunciations))
        rate = self.sampling_rate
        audio = []
        for piece in pieces:
            inputs = self.tokenizer(piece, return_tensors="np")
            input_ids = np.asarray(inputs["input_ids"], dtype=np.int64)
            if input_ids.shape[1] == 0:
                continue  # nothing the model can pronounce (punctuation or foreign script only)
            waveform = session.run(None, {"input_ids": input_ids})[0]
            audio.append(np.clip(np.asarray(waveform, dtype="float32").reshape(-1), -1.0, 1.0))
            audio.append(np.zeros(int(rate * 0.18), dtype="float32"))
        if not audio:
            raise ValueError("The text contains nothing this voice can pronounce")
        sf.write(target, np.concatenate(audio[:-1]), rate, subtype="PCM_16")
        return target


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
    pace = 125 + variant // 64
    article = "An" if age in ("adult", "older") else "A"
    return f"{article} {age} {person}, {resonance} resonance, {texture} voice, {delivery} delivery at {pace} words per minute"


class VoxCPMVoice(Component):
    """Keep the model in its own venv, with one child per loaded adapter."""

    gpu_capable = False  # Device selection happens inside VoxCPM.
    worker = "voxcpm_worker.py"
    settings: dict = {}  # cfg_value and inference_timesteps, set per job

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
    def _reply(child, action: str) -> None:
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
        self._reply(child, "generating speech")

    def synthesize(self, text: str, target: Path, pronunciations: dict | None = None, seed: int = 555,
                   *, description: str = "An adult speaker with a clear, steady voice",
                   reference: Path | None = None, style: str = "", clip: Path | None = None,
                   clip_text: str = "") -> Path:
        text = khmer.verbalize(text, pronunciations)
        if not text.strip():
            raise ValueError("The text contains nothing this voice can pronounce")
        if clip is not None:  # an authorized recording chosen by the user
            if not clip.is_file():
                raise ValueError(f"The voice reference clip is missing: {clip.name}")
            prompt = {"ref_wav_path": str(clip.resolve())}
            if clip_text.strip():  # with its exact transcript the model also continues from the recording
                prompt.update(prompt_wav_path=str(clip.resolve()), prompt_text=clip_text.strip())
            self._generate(f"({style}){text}" if style and not clip_text.strip() else text, target, seed, **prompt)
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
        if style:  # with a transcript the model continues the recording and reads the tag aloud
            self._generate(f"({style}){text}", target, seed, ref_wav_path=str(reference.resolve()))
        else:
            self._generate(text, target, seed, prompt_wav_path=str(reference.resolve()),
                           prompt_text=VOXCPM_REFERENCE_TEXT)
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
