"""The main loop: listen for "Hey Friday", hear the request, think, speak."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from . import safety
from .audio import Mic, Speaker, chime
from .brain import Brain, match_reflex
from .config import Config
from .ears import Ears
from .overlay_bridge import OverlayBridge
from .voice import SentenceChunker, Voice, clean_for_speech

log = logging.getLogger("friday")


class Timer:
    """Measures each step so we can see where the time goes."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks: list[tuple[str, float]] = []

    def mark(self, name: str):
        self.marks.append((name, (time.perf_counter() - self.t0) * 1000))

    def summary(self) -> str:
        return "  ".join(f"{n} {ms:.0f}ms" for n, ms in self.marks)


class Friday:
    def __init__(self, cfg: Config, use_mic: bool = True):
        self.cfg = cfg
        self.overlay = OverlayBridge(cfg.overlay.host, cfg.overlay.port)
        if cfg.overlay.enabled:
            self.overlay.on_command = lambda c: self.toggle_mute() if c == "mute" else None
            self.overlay.start()
        self.voice = Voice(cfg)
        self.speaker = Speaker(self.voice.sample_rate, cfg.voice.speaker_device)
        self.brain = Brain(cfg)
        self.brain.warm_up()
        self.ears = Ears(cfg) if use_mic else None
        self.mic = Mic(cfg.ears.mic_device) if use_mic else None
        self.state = "idle"
        self.muted = False
        self._cancel = threading.Event()
        self._turn: threading.Thread | None = None
        self._chime_up = chime(self.voice.sample_rate, up=True)
        self._chime_down = chime(self.voice.sample_rate, up=False)

    # ---- state ---------------------------------------------------------------
    def set_state(self, state: str, text: str | None = None):
        self.state = state
        self.overlay.send(state=state, text=text)
        log.debug("state -> %s", state)

    def toggle_mute(self):
        self.muted = not self.muted
        if self.mic:
            self.mic.muted = self.muted
        self.interrupt()
        self.set_state("muted" if self.muted else "idle")
        log.info("microphone %s", "muted" if self.muted else "on")

    def interrupt(self):
        """Stop talking and thinking right now."""
        self._cancel.set()
        self.speaker.stop()

    # ---- one request -----------------------------------------------------------
    def handle(self, text: str, timer: Timer | None = None) -> threading.Thread:
        self.interrupt()
        if self._turn and self._turn.is_alive():
            self._turn.join(timeout=1)
        self._cancel = threading.Event()
        self._turn = threading.Thread(
            target=self._run_turn, args=(text, self._cancel, timer or Timer()), daemon=True
        )
        self._turn.start()
        return self._turn

    def _speak(self, text: str, cancel: threading.Event, timer: Timer, first: list):
        text = clean_for_speech(text)
        if not text or cancel.is_set():
            return
        for audio in self.voice.stream(text):
            if cancel.is_set():
                return
            if not first:
                first.append(True)
                timer.mark("first_audio")
                self.set_state("speaking")
            self.speaker.play(audio)

    def _run_turn(self, text: str, cancel: threading.Event, timer: Timer):
        log.info("you: %s", text)
        self.set_state("thinking", text)
        first: list = []
        reflex = match_reflex(text)
        if reflex:
            verdict = safety.check(reflex.command)
            if verdict.allowed:
                self._do_reflex(reflex.command)
                if reflex.reply:
                    self._speak(reflex.reply, cancel, timer, first)
                log.info("friday (reflex): %s", reflex.reply or "-")
                reply = reflex.reply or ""
            else:
                reply = ""
        else:
            chunker = SentenceChunker()
            parts: list[str] = []
            got_token = False
            for delta in self.brain.stream(text, cancel):
                if cancel.is_set():
                    break
                if not got_token:
                    got_token = True
                    timer.mark(f"first_token({self.brain.last_lane})")
                parts.append(delta)
                for sentence in chunker.push(delta):
                    self._speak(sentence, cancel, timer, first)
            for sentence in chunker.flush():
                self._speak(sentence, cancel, timer, first)
            reply = "".join(parts).strip()
            log.info("friday (%s): %s", self.brain.last_lane, reply)
            if not cancel.is_set():
                self.brain.remember(text, reply)
        log.info("timing: %s", timer.summary())
        while not cancel.is_set() and self.speaker.busy:
            self.overlay.send(level=self.speaker.level * 4)
            time.sleep(0.05)
        if cancel.is_set() or self.muted:
            return
        if self.mic is not None and not (reflex and reflex.command in ("stop", "mute")):
            self._begin_listening(self.cfg.ears.follow_up_s, follow_up=True)
        else:
            self.set_state("idle")

    def _do_reflex(self, command: str):
        if command == "stop":
            self.speaker.stop()
        elif command == "mute":
            threading.Timer(2.5, self.toggle_mute).start()
        elif command == "offline_on":
            self.brain.offline_only = True
            self.voice.force_offline = True
        elif command == "offline_off":
            self.brain.offline_only = False
            self.voice.force_offline = False

    # ---- listening loop -------------------------------------------------------
    def _begin_listening(self, seconds: float, follow_up: bool = False):
        if self.mic:
            time.sleep(0.12)  # let the speaker's echo die away
            self.mic.flush()
        if self.ears:
            self.ears.vad.reset()
        self._listen_until = time.monotonic() + seconds
        self._follow_up = follow_up
        self.set_state("listening")

    def on_wake(self):
        log.info("wake word heard")
        self.interrupt()
        self.speaker.play(self._chime_up)
        self._begin_listening(self.cfg.ears.listen_timeout_s)

    def run(self):
        assert self.mic and self.ears
        self.mic.start()
        self._listen_until = 0.0
        self._follow_up = False
        self._start_hotkey()
        self.set_state("idle")
        log.info('Ready. Say "Hey Friday". Mute hotkey: %s. Ctrl+C to quit.', self.cfg.mute_hotkey)
        try:
            while True:
                chunk = self.mic.read()
                if chunk is None or self.muted:
                    continue
                level = float(np.sqrt(np.mean(chunk**2)))
                if self.state == "listening":
                    self._listen_step(chunk, level)
                elif self.ears.wake.feed(chunk):
                    self.ears.wake.reset()
                    self.on_wake()
        except KeyboardInterrupt:
            log.info("bye")
        finally:
            self.mic.stop()

    def _listen_step(self, chunk: np.ndarray, level: float):
        self.overlay.send(level=level * 12)
        segments = self.ears.vad.feed(chunk)
        if self.ears.vad.hearing_speech:
            self._listen_until = max(self._listen_until, time.monotonic() + 1.5)
        for seg in segments:
            timer = Timer()  # starts when the speech detector says you stopped talking
            text = self.ears.stt.transcribe(seg)
            timer.mark("heard")
            if text and len(text.strip(" .,!?")) > 1:
                self.handle(text, timer)
                return
        if time.monotonic() > self._listen_until:
            if not self._follow_up:
                self.speaker.play(self._chime_down)
            self.set_state("idle")
            self.ears.wake.reset()

    def _start_hotkey(self):
        try:
            from pynput import keyboard

            keyboard.GlobalHotKeys({self.cfg.mute_hotkey: self.toggle_mute}).start()
        except Exception as e:  # noqa: BLE001
            log.info("mute hotkey unavailable: %s", e)
