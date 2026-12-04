"""FRIDAY's voice.

Online: Microsoft's neural voices (the ones Edge "Read aloud" uses). Free, no key, and
far more human than any voice small enough to run on a laptop. Only the reply text is
sent; your audio never is.
Offline, or if Microsoft doesn't answer quickly: Kokoro, running on the laptop.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time

import numpy as np

from .config import Config

log = logging.getLogger("friday.voice")


class KokoroVoice:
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
        log.info("offline voice ready in %.1fs (%s)", time.perf_counter() - t, self.speaker)

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        samples, _ = self._tts.create(
            text, voice=speaker or self.speaker, speed=self.speed, lang="en-us"
        )
        return np.asarray(samples, dtype=np.float32)


class EdgeVoice:
    """Microsoft neural voices through edge-tts, decoded to raw audio with miniaudio."""

    def __init__(self, voice: str, rate: str = "+0%", pitch: str = "+0Hz", timeout: float = 2.5):
        import edge_tts  # noqa: F401  (fail early if missing)

        self.voice, self.rate, self.pitch, self.timeout = voice, rate, pitch, timeout
        self.sample_rate = 24_000
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="edge-tts").start()

    async def _fetch(self, text: str, voice: str) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(
            text, voice, rate=self.rate, pitch=self.pitch, connect_timeout=3, max_retries=1
        )
        mp3 = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3 += chunk["data"]
        return bytes(mp3)

    def say(self, text: str, voice: str | None = None) -> np.ndarray:
        import miniaudio

        fut = asyncio.run_coroutine_threadsafe(self._fetch(text, voice or self.voice), self._loop)
        mp3 = fut.result(timeout=self.timeout + len(text) / 40)
        if not mp3:
            raise RuntimeError("no audio returned")
        pcm = miniaudio.decode(
            mp3,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=self.sample_rate,
        )
        return np.frombuffer(pcm.samples, dtype=np.float32).copy()


class Voice:
    """Uses the online voice when it can, the offline one when it can't."""

    def __init__(self, cfg: Config):
        self.cfg = cfg.voice
        self.offline = KokoroVoice(cfg)
        self.sample_rate = 24_000
        self.online: EdgeVoice | None = None
        self.force_offline = False
        self._online_retry_at = 0.0
        if cfg.voice.engine == "edge":
            try:
                self.online = EdgeVoice(
                    cfg.voice.edge_voice, cfg.voice.edge_rate, cfg.voice.edge_pitch
                )
                threading.Thread(target=self._warm, daemon=True).start()
            except ImportError as e:
                log.warning("online voice unavailable (%s), using offline voice", e)

    def _warm(self):
        try:
            t = time.perf_counter()
            self.online.say("Hi.")
            log.info("online voice ready in %.1fs (%s)", time.perf_counter() - t, self.cfg.edge_voice)
        except Exception as e:  # noqa: BLE001
            log.info("online voice not reachable yet (%s), offline voice for now", e)
            self._online_retry_at = time.monotonic() + 30

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        """``speaker`` forces a specific offline Kokoro voice (used by tests)."""
        use_online = (
            self.online is not None
            and speaker is None
            and not self.force_offline
            and time.monotonic() > self._online_retry_at
        )
        if use_online:
            try:
                return self.online.say(text)
            except Exception as e:  # noqa: BLE001
                log.info("online voice failed (%s), switching to offline voice for 60s", e)
                self._online_retry_at = time.monotonic() + 60
        return self.offline.say(text, speaker)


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
