"""FRIDAY's voice: Kokoro text to speech, running on the laptop."""

from __future__ import annotations

import logging
import re
import time

import numpy as np

from .config import Config

log = logging.getLogger("friday.voice")


class Voice:
    """Kokoro v1.0 (82M parameters) through kokoro-onnx.

    The full-precision model is used on purpose: on laptop CPUs it is about four times
    faster than the int8 one, and espeak-ng means every word gets pronounced.
    """

    def __init__(self, cfg: Config):
        from kokoro_onnx import Kokoro

        d = cfg.model_path(cfg.voice.model_dir)
        t = time.perf_counter()
        self._tts = Kokoro(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
        self.sample_rate = 24_000
        self.speaker = cfg.voice.speaker
        speaker_id(self.speaker)  # fail early on a typo
        self.speed = cfg.voice.speed
        self.say("ok")  # warm-up so the first real reply isn't slow
        log.info("voice ready in %.1fs (%s)", time.perf_counter() - t, self.speaker)

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        samples, _ = self._tts.create(
            text, voice=speaker or self.speaker, speed=self.speed, lang="en-us"
        )
        return np.asarray(samples, dtype=np.float32)


SPEAKERS = (
    "af_alloy,af_aoede,af_bella,af_heart,af_jessica,af_kore,af_nicole,af_nova,af_river,"
    "af_sarah,af_sky,am_adam,am_echo,am_eric,am_fenrir,am_liam,am_michael,am_onyx,"
    "am_puck,am_santa,bf_alice,bf_emma,bf_isabella,bf_lily,bm_daniel,bm_fable,bm_george,"
    "bm_lewis"
).split(",")


def speaker_id(name: str) -> int:
    """Index of a voice name; raises if the name is unknown."""
    try:
        return SPEAKERS.index(name)
    except ValueError:
        raise ValueError(f"Unknown voice {name!r}. Try one of: {', '.join(SPEAKERS)}") from None


_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+|$)")
_SOFT = re.compile(r"([,;:—–-])\s+")


class SentenceChunker:
    """Collects streamed words and hands out speakable pieces as early as possible.

    The first piece is cut at a comma if it is long enough, so FRIDAY starts talking
    sooner. Later pieces wait for a full sentence so the voice sounds natural.
    """

    def __init__(self, first_min: int = 18, soft_max: int = 120):
        self.buf = ""
        self.first = True
        self.first_min = first_min
        self.soft_max = soft_max

    def push(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            m = _END.search(self.buf)
            cut = m.end() if m else None
            if cut is None:
                limit = self.first_min if self.first else self.soft_max
                if len(self.buf) >= limit:
                    soft = [s for s in _SOFT.finditer(self.buf) if s.end() >= limit // 2]
                    if soft:
                        cut = soft[0].end()
            if cut is None:
                break
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if clean_for_speech(piece):
                out.append(piece)
                self.first = False
        return out

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if clean_for_speech(piece) else []


def clean_for_speech(text: str) -> str:
    """Strip markdown and emoji the voice would read out literally."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿]", "", text)
    return re.sub(r"\s+", " ", text).strip()
