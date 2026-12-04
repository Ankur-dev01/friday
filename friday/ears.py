"""Hearing: the "Hey Friday" wake word, speech detection, and speech to text.

All three run on the laptop with sherpa-onnx. No audio ever leaves the machine.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from .audio import MIC_RATE
from .config import Config

log = logging.getLogger("friday.ears")


def write_keywords(model_dir: Path, phrases: list[str], boost: float, threshold: float) -> Path:
    """Turn plain phrases like "HEY FRIDAY" into the token file the spotter needs.

    The spotter is open-vocabulary, so a new wake word needs no training.
    """
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(model_dir / "bpe.model"))
    lines = []
    for phrase in phrases:
        phrase = phrase.upper().strip()
        pieces = " ".join(sp.encode(phrase, out_type=str))
        tag = phrase.replace(" ", "_")
        lines.append(f"{pieces} :{boost} #{threshold} @{tag}")
    out = model_dir / "friday_keywords.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


class WakeWord:
    def __init__(self, cfg: Config):
        import sherpa_onnx

        d = cfg.model_path(cfg.wake.model_dir)
        kw_file = write_keywords(d, cfg.wake.phrases, cfg.wake.boost, cfg.wake.threshold)
        stem = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / f"encoder-{stem}"),
            decoder=str(d / f"decoder-{stem}"),
            joiner=str(d / f"joiner-{stem}"),
            keywords_file=str(kw_file),
            num_threads=1,
            keywords_score=cfg.wake.boost,
            keywords_threshold=cfg.wake.threshold,
            num_trailing_blanks=1,
        )
        self._stream = self._kws.create_stream()

    def feed(self, samples: np.ndarray) -> str | None:
        """Returns the phrase if the wake word was just heard."""
        self._stream.accept_waveform(MIC_RATE, samples)
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            hit = self._kws.get_result(self._stream)
            if hit:
                self._kws.reset_stream(self._stream)
                return hit
        return None

    def reset(self):
        self._kws.reset_stream(self._stream)


class Transcriber:
    """NVIDIA Parakeet TDT 0.6B v3 (int8). Fast on CPU, doesn't invent words in silence."""

    def __init__(self, cfg: Config):
        import sherpa_onnx

        d = cfg.model_path(cfg.ears.stt_model_dir)
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=cfg.ears.threads,
            model_type="nemo_transducer",
            decoding_method="greedy_search",
        )

    def transcribe(self, samples: np.ndarray) -> str:
        s = self._rec.create_stream()
        s.accept_waveform(MIC_RATE, samples)
        self._rec.decode_stream(s)
        return s.result.text.strip()


class SpeechDetector:
    """Silero VAD: finds where you start and stop talking."""

    WINDOW = 512

    def __init__(self, cfg: Config):
        import sherpa_onnx

        vc = sherpa_onnx.VadModelConfig()
        vc.silero_vad.model = str(cfg.model_path(cfg.ears.vad_model))
        vc.silero_vad.threshold = 0.5
        vc.silero_vad.min_silence_duration = cfg.ears.end_silence_s
        vc.silero_vad.min_speech_duration = 0.2
        vc.silero_vad.max_speech_duration = 20
        vc.silero_vad.window_size = self.WINDOW
        vc.sample_rate = MIC_RATE
        vc.num_threads = 1
        self._cfg = vc
        self._vad = sherpa_onnx.VoiceActivityDetector(vc, buffer_size_in_seconds=30)
        self._pending = np.zeros(0, dtype=np.float32)

    def reset(self):
        self._vad.reset()
        self._pending = np.zeros(0, dtype=np.float32)

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        """Feed audio; returns any finished utterances."""
        buf = np.concatenate([self._pending, samples])
        n = len(buf) // self.WINDOW * self.WINDOW
        for i in range(0, n, self.WINDOW):
            self._vad.accept_waveform(buf[i : i + self.WINDOW])
        self._pending = buf[n:]
        out = []
        while not self._vad.empty():
            out.append(np.array(self._vad.front.samples, dtype=np.float32))
            self._vad.pop()
        return out

    @property
    def hearing_speech(self) -> bool:
        return self._vad.is_speech_detected()


class Ears:
    """Puts the three together."""

    def __init__(self, cfg: Config):
        t = time.perf_counter()
        self.wake = WakeWord(cfg)
        self.vad = SpeechDetector(cfg)
        self.stt = Transcriber(cfg)
        log.info("ears ready in %.1fs", time.perf_counter() - t)
