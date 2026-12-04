"""Settings for FRIDAY.

Everything has a sensible default. Override any value in ``config.toml`` next to
the project folder, and put secrets (the Groq key) in ``.env``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("FRIDAY_MODELS", ROOT / "models"))
DATA_DIR = Path(os.environ.get("FRIDAY_DATA", ROOT / "data"))


@dataclass
class WakeConfig:
    phrases: list[str] = field(default_factory=lambda: ["HEY FRIDAY"])
    # Higher score = easier to trigger. Higher threshold = harder to trigger.
    boost: float = 2.0
    threshold: float = 0.20
    model_dir: str = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


@dataclass
class EarsConfig:
    stt_model_dir: str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    vad_model: str = "silero_vad.onnx"
    # How long a pause means "I'm done talking". Lower = faster, but may cut you off.
    end_silence_s: float = 0.45
    # Give up listening if nothing is said for this long after the wake word.
    listen_timeout_s: float = 6.0
    # After FRIDAY answers, keep listening this long for a follow-up without "Hey Friday".
    follow_up_s: float = 5.0
    threads: int = 4
    mic_device: int | str | None = None


@dataclass
class VoiceConfig:
    # "edge" = Microsoft neural voice online, Kokoro offline. "kokoro" = always offline.
    engine: str = "edge"
    # Natural male voices: en-US-AndrewMultilingualNeural, en-US-BrianMultilingualNeural,
    # en-US-ChristopherNeural, en-US-GuyNeural, en-GB-RyanNeural, en-IN-PrabhatNeural
    edge_voice: str = "en-US-AndrewMultilingualNeural"
    edge_rate: str = "+4%"
    edge_pitch: str = "+0Hz"
    # How long to wait for the first audio before using the offline voice instead.
    edge_timeout_s: float = 6.0
    # Offline voice: "piper" (light, fast) or "kokoro" (more natural, but slower than
    # real time on the laptop's CPU in our first test)
    offline_engine: str = "piper"
    piper_model_dir: str = "vits-piper-en_US-ryan-medium"
    # CPU threads for the offline voice. 0 = let it decide.
    threads: int = 0
    model_dir: str = "kokoro-v1.0"
    # Male English voices: am_michael, am_adam, am_eric, am_liam, am_onyx, am_fenrir,
    # bm_george, bm_daniel, bm_lewis, bm_fable
    speaker: str = "am_michael"
    speed: float = 1.08
    speaker_device: int | str | None = None


@dataclass
class BrainConfig:
    # Tried in order. If one fails (no key, offline, rate limit), the next is used.
    groq_models: list[str] = field(
        default_factory=lambda: ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    )
    groq_url: str = "https://api.groq.com/openai/v1/chat/completions"
    cloud_timeout_s: float = 2.5
    max_tokens: int = 220
    temperature: float = 0.8
    # Local offline brain (OpenVINO). "GPU" uses the Intel Arc graphics.
    local_model_dir: str = "Qwen3-4B-int4-ov"
    local_device: str = "GPU"
    preload_local: bool = True
    offline_only: bool = False
    history_turns: int = 8


@dataclass
class OverlayConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765
    # Started automatically if it exists. Built by GitHub Actions from overlay/.
    exe: str = "bin/friday-overlay.exe"


@dataclass
class Config:
    user_name: str = "Ankur"
    wake: WakeConfig = field(default_factory=WakeConfig)
    ears: EarsConfig = field(default_factory=EarsConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    mute_hotkey: str = "<ctrl>+<alt>+f"

    def model_path(self, name: str) -> Path:
        return MODELS_DIR / name


def _merge(obj, data: dict):
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        if is_dataclass(cur) and isinstance(data[f.name], dict):
            _merge(cur, data[f.name])
        else:
            setattr(obj, f.name, data[f.name])
    return obj


def load_env(path: Path = ROOT / ".env") -> None:
    """Tiny .env reader so we don't need another dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load(path: Path | None = None) -> Config:
    load_env()
    cfg = Config()
    path = path or ROOT / "config.toml"
    if path.exists():
        with open(path, "rb") as fh:
            _merge(cfg, tomllib.load(fh))
    return cfg
