"""The hub's routing choices, saved in the app settings and turned into movie job parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class HubConfig:
    voice_mode: str = "design"  # design | clone
    description: str = ""
    style: str = ""
    clip: str = ""  # an authorized reference recording on this computer
    clip_text: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 24  # chosen by ear over 8
    mode: str = "full"  # full | dub | subtitle
    output_folder: str = ""
    sidecars: bool = False  # also save .srt beside each film in the output folder
    translator_mode: str = "api"  # api | web
    batch_size: int = 200  # a reply for this many arrives well inside the time limit
    workers: int = 2
    visual_hints: bool = True  # small frames go to Gemini with the text, to judge age and sex
    clone_film_voices: bool = False  # the user confirms they may clone this film's actors

    @classmethod
    def load(cls, settings) -> "HubConfig":
        config = cls()
        for item in fields(cls):
            value = settings.value(f"hub/{item.name}")
            if value not in (None, ""):
                kind = type(getattr(config, item.name))
                setattr(config, item.name, str(value).lower() == "true" if kind is bool else kind(value))
        if config.batch_size == 600:  # the earlier default: a full episode in one request times out
            config.batch_size = 200
        if config.inference_timesteps == 8:  # the earlier default
            config.inference_timesteps = 24
        return config

    def save(self, settings) -> None:
        for name, value in asdict(self).items():
            settings.setValue(f"hub/{name}", value)

    def translate_params(self) -> dict:
        return {"translate_mode": self.translator_mode, "translate_batch": self.batch_size,
                "translate_workers": self.workers, "visual_hints": self.visual_hints}

    def job_params(self, source: str, uploaded_clip: str = "") -> dict:
        params = {"input": source, "mode": self.mode, "models": {"voice": "tts-voxcpm2"},
                  "cfg_value": self.cfg_value, "inference_timesteps": self.inference_timesteps,
                  "clone_film_voices": self.clone_film_voices,
                  **self.translate_params()}
        if self.style:
            params["voice_style"] = self.style
        if self.voice_mode == "clone" and uploaded_clip:
            params["voice_clip"] = uploaded_clip
            if self.clip_text:
                params["voice_clip_text"] = self.clip_text
        elif self.description:
            params["voice_description"] = self.description
        return params
