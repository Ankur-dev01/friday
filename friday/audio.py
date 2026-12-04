"""Microphone in, speaker out. Both run on their own threads so nothing blocks."""

from __future__ import annotations

import logging
import queue
import threading

import numpy as np

log = logging.getLogger("friday.audio")

MIC_RATE = 16_000
MIC_BLOCK = 1_600  # 100 ms


class Mic:
    """Streams 16 kHz mono float32 blocks into a queue."""

    def __init__(self, device=None):
        import sounddevice as sd

        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.muted = False
        self._stream = sd.InputStream(
            samplerate=MIC_RATE,
            channels=1,
            dtype="float32",
            blocksize=MIC_BLOCK,
            device=device,
            callback=self._on_audio,
        )

    def _on_audio(self, indata, frames, time_info, status):  # audio thread
        if status:
            log.debug("mic status: %s", status)
        if not self.muted:
            self.q.put(indata[:, 0].copy())

    def start(self):
        self._stream.start()

    def stop(self):
        self._stream.stop()
        self._stream.close()

    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self):
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break


class Speaker:
    """Plays chunks of audio back to back. ``stop()`` cuts it off instantly."""

    def __init__(self, sample_rate: int, device=None):
        import sounddevice as sd

        self.rate = sample_rate
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self.level = 0.0  # loudness of what is playing now, for the orb
        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(sample_rate * 0.02),
            device=device,
            callback=self._fill,
        )
        self._stream.start()

    def _fill(self, outdata, frames, time_info, status):  # audio thread
        with self._lock:
            while len(self._buf) < frames and not self._q.empty():
                nxt = self._q.get_nowait()
                if nxt is not None:
                    self._buf = np.concatenate([self._buf, nxt])
            n = min(frames, len(self._buf))
            outdata[:n, 0] = self._buf[:n]
            outdata[n:, 0] = 0
            self.level = float(np.sqrt(np.mean(self._buf[:n] ** 2))) if n else 0.0
            self._buf = self._buf[n:]
            if n == 0 and self._q.empty():
                self._idle.set()

    def play(self, samples: np.ndarray):
        self._idle.clear()
        self._q.put(np.asarray(samples, dtype=np.float32))

    def stop(self):
        with self._lock:
            while not self._q.empty():
                self._q.get_nowait()
            self._buf = np.zeros(0, dtype=np.float32)
            self.level = 0.0
            self._idle.set()

    @property
    def busy(self) -> bool:
        return not self._idle.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)


def chime(rate: int, up: bool = True) -> np.ndarray:
    """A short soft two-note blip so you know FRIDAY heard the wake word."""
    notes = (660, 990) if up else (990, 660)
    parts = []
    for f in notes:
        t = np.arange(int(rate * 0.06)) / rate
        env = np.sin(np.pi * t / t[-1]) ** 2
        parts.append(0.18 * env * np.sin(2 * np.pi * f * t))
    return np.concatenate(parts).astype(np.float32)
