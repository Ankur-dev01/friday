"""FRIDAY's voice.

Online: Microsoft's neural voices (the ones Edge "Read aloud" uses). Free, no key, and
far more human than any voice small enough to run on a laptop. Only the reply text is
sent; your audio never is.
Offline, or if Microsoft doesn't answer quickly: Kokoro, running on the laptop.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import threading
import time
from collections.abc import Iterator

import numpy as np

from .config import Config

log = logging.getLogger("friday.voice")


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x
    n = int(len(x) * dst / src)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class KokoroVoice:
    """Kokoro v1.0 (82M parameters) through kokoro-onnx. Natural, but heavy for a laptop CPU.

    The full-precision model is used on purpose: on CPUs it is about four times faster
    than the int8 one, and espeak-ng means every word gets pronounced.
    """

    def __init__(self, cfg: Config):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        d = cfg.model_path(cfg.voice.model_dir)
        t = time.perf_counter()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cfg.voice.threads:
            opts.intra_op_num_threads = cfg.voice.threads
        session = ort.InferenceSession(
            str(d / "kokoro-v1.0.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._tts = Kokoro.from_session(session, str(d / "voices-v1.0.bin"))
        self.sample_rate = 24_000
        self.speaker = cfg.voice.speaker
        speaker_id(self.speaker)  # fail early on a typo
        self.speed = cfg.voice.speed
        self.say("ok")  # warm-up so the first real reply isn't slow
        log.info("offline voice ready in %.1fs (kokoro %s)", time.perf_counter() - t, self.speaker)

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        samples, _ = self._tts.create(
            text, voice=speaker or self.speaker, speed=self.speed, lang="en-us"
        )
        return np.asarray(samples, dtype=np.float32)


class PiperVoice:
    """Piper (piper-tts). Less natural than Kokoro but about 30x faster on a CPU."""

    def __init__(self, cfg: Config):
        try:
            from piper_tts import PiperVoice as _Piper
        except ImportError:  # older releases
            from piper import PiperVoice as _Piper

        d = cfg.model_path(cfg.voice.piper_model_dir)
        onnx = next(d.glob("*.onnx"))
        t = time.perf_counter()
        self._tts = _Piper.load(onnx, config_path=onnx.with_suffix(".onnx.json"))
        self._rate = self._tts.config.sample_rate
        self.sample_rate = 24_000
        self.say("ok")
        log.info("offline voice ready in %.1fs (piper %s)", time.perf_counter() - t, d.name)

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        chunks = [c.audio_float_array for c in self._tts.synthesize(text)]
        audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
        return _resample(audio, self._rate, self.sample_rate)


class Mp3Stream:
    """Decodes an MP3 that arrives in pieces, handing out audio as soon as it is safe."""

    FRAME = 1152

    def __init__(self, sample_rate: int):
        self.rate = sample_rate
        self.buf = bytearray()
        self.sent = 0
        self._since_decode = 0

    def push(self, data: bytes, final: bool = False) -> np.ndarray:
        import miniaudio

        self.buf += data
        self._since_decode += len(data)
        if not final and self._since_decode < 2400:  # about 0.4 s of audio
            return np.zeros(0, dtype=np.float32)
        self._since_decode = 0
        try:
            pcm = miniaudio.decode(
                bytes(self.buf),
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=self.rate,
            )
        except miniaudio.DecodeError:
            return np.zeros(0, dtype=np.float32)
        samples = np.frombuffer(pcm.samples, dtype=np.float32)
        # The last frame may be cut off mid-way, so hold it back until more arrives.
        safe = len(samples) if final else max(0, len(samples) - 2 * self.FRAME)
        out = samples[self.sent : safe].copy()
        self.sent = max(self.sent, safe)
        return out


class EdgeVoice:
    """Microsoft neural voices through edge-tts, played while they download."""

    def __init__(self, voice: str, rate: str = "+0%", pitch: str = "+0Hz", first_timeout: float = 6.0):
        import edge_tts  # noqa: F401  (fail early if missing)

        self.voice, self.rate, self.pitch = voice, rate, pitch
        self.first_timeout = first_timeout
        self.sample_rate = 24_000
        self._loop = asyncio.new_event_loop()
        self._connector = None
        threading.Thread(target=self._loop.run_forever, daemon=True, name="edge-tts").start()

    async def _pump(self, text: str, voice: str, out: queue.Queue):
        import aiohttp
        import edge_tts

        if self._connector is None:  # shared: keeps DNS and TLS state between sentences
            self._connector = aiohttp.TCPConnector(ttl_dns_cache=3600, limit=8)
        dec = Mp3Stream(self.sample_rate)
        try:
            comm = edge_tts.Communicate(
                text, voice, rate=self.rate, pitch=self.pitch,
                connector=self._connector, connect_timeout=5, max_retries=1,
            )
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    pcm = dec.push(chunk["data"])
                    if len(pcm):
                        out.put(pcm)
            tail = dec.push(b"", final=True)
            if len(tail):
                out.put(tail)
            out.put(None)
        except Exception as e:  # noqa: BLE001
            out.put(e)

    def stream(self, text: str, voice: str | None = None) -> Iterator[np.ndarray]:
        """Yields audio pieces as they arrive. Raises if nothing arrives in time."""
        q: queue.Queue = queue.Queue()
        asyncio.run_coroutine_threadsafe(self._pump(text, voice or self.voice, q), self._loop)
        timeout = self.first_timeout
        got_any = False
        while True:
            try:
                item = q.get(timeout=timeout)
            except queue.Empty:
                if got_any:
                    return
                raise TimeoutError(f"no audio within {timeout:.1f}s") from None
            if item is None:
                if not got_any:
                    raise RuntimeError("no audio returned")
                return
            if isinstance(item, Exception):
                if got_any:
                    log.info("online voice cut off: %s", item)
                    return
                raise item
            got_any = True
            timeout = 8.0
            yield item

    def say(self, text: str, voice: str | None = None) -> np.ndarray:
        parts = list(self.stream(text, voice))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class Voice:
    """Uses the online voice when it can, the offline one when it can't."""

    def __init__(self, cfg: Config):
        self.cfg = cfg.voice
        self.offline = PiperVoice(cfg) if cfg.voice.offline_engine == "piper" else KokoroVoice(cfg)
        self.sample_rate = 24_000
        self.online: EdgeVoice | None = None
        self.force_offline = False
        self._online_retry_at = 0.0
        if cfg.voice.engine == "edge":
            try:
                self.online = EdgeVoice(
                    cfg.voice.edge_voice, cfg.voice.edge_rate, cfg.voice.edge_pitch,
                    first_timeout=cfg.voice.edge_timeout_s,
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

    def _online_ok(self, speaker: str | None) -> bool:
        return (
            self.online is not None
            and speaker is None
            and not self.force_offline
            and time.monotonic() > self._online_retry_at
        )

    def stream(self, text: str, speaker: str | None = None) -> Iterator[np.ndarray]:
        """Yields pieces of speech as soon as each is ready."""
        if self._online_ok(speaker):
            try:
                yield from self.online.stream(text)
                return
            except Exception as e:  # noqa: BLE001
                log.info("online voice failed (%s), offline voice for 60s", e)
                self._online_retry_at = time.monotonic() + 60
        yield self.offline.say(text, speaker)

    def say(self, text: str, speaker: str | None = None) -> np.ndarray:
        """``speaker`` forces a specific offline Kokoro voice (used by tests)."""
        parts = list(self.stream(text, speaker))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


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
