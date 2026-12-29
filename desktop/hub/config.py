"""The hub's routing choices, saved in the app settings and turned into movie job parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class HubConfig:
    translator: str = "gemini"  # gemini | local
    voice_engine: str = "voxcpm2"  # voxcpm2 | fast
    voice_mode: str = "design"  # design | clone
    description: str = ""
    style: str = ""
    clip: str = ""  # an authorized reference recording on this computer
    clip_text: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    mode: str = "full"  # full | dub | subtitle
    output_folder: str = ""
    theme: str = "dark"

    @classmethod
    def load(cls, settings) -> "HubConfig":
        config = cls()
        for item in fields(cls):
            value = settings.value(f"hub/{item.name}")
            if value not in (None, ""):
                setattr(config, item.name, type(getattr(config, item.name))(value))
        return config

    def save(self, settings) -> None:
        for name, value in asdict(self).items():
            settings.setValue(f"hub/{name}", value)

    def job_params(self, source: str, uploaded_clip: str = "") -> dict:
        params = {"input": source, "mode": self.mode, "translator": self.translator}
        if self.voice_engine == "voxcpm2":
            params["models"] = {"voice": "tts-voxcpm2"}
            params["cfg_value"] = self.cfg_value
            params["inference_timesteps"] = self.inference_timesteps
            if self.style:
                params["voice_style"] = self.style
            if self.voice_mode == "clone" and uploaded_clip:
                params["voice_clip"] = uploaded_clip
                if self.clip_text:
                    params["voice_clip_text"] = self.clip_text
            elif self.description:
                params["voice_description"] = self.description
        else:
            params["dual_voice"] = True
        return params
