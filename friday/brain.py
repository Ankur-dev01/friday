"""Deciding what to say.

Three routes, fastest first:
1. Reflex: a handful of fixed commands answered instantly with no AI at all.
2. Cloud: Groq's free tier, streamed so FRIDAY can start talking within a second.
3. Local: a small Qwen3 model on the Intel Arc graphics (OpenVINO), used when offline,
   when the free limits run out, or when offline mode is switched on.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import random
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from .config import Config
from .persona import system_prompt

log = logging.getLogger("friday.brain")


@dataclass
class Reflex:
    command: str  # stop | time | date | mute | offline_on | offline_off | bye
    reply: str | None


def _pick(*options: str) -> str:
    return random.choice(options)


_REFLEX_RULES: list[tuple[str, re.Pattern]] = [
    ("stop", re.compile(r"^(stop|cancel|never ?mind|shut up|quiet|be quiet|enough)\W*$")),
    ("time", re.compile(r"^(what('?s| is) the time|what time is it|time)( now)?( please)?\W*$")),
    ("date", re.compile(r"^(what('?s| is) (the|today'?s) date|what day is (it|today))( today)?\W*$")),
    ("mute", re.compile(r"^(go to sleep|stop listening|mute( yourself)?)\W*$")),
    ("offline_on", re.compile(r"^(go|switch to|turn on) offline( mode)?\W*$")),
    ("offline_off", re.compile(r"^(go|switch to|turn on) online( mode)?|turn off offline( mode)?\W*$")),
]


def match_reflex(text: str) -> Reflex | None:
    t = re.sub(r"^(hey |ok |okay )?friday[, ]*", "", text.lower().strip())
    t = re.sub(r"[.!?,]+$", "", t).strip()
    for cmd, pat in _REFLEX_RULES:
        if pat.match(t):
            return Reflex(cmd, _reflex_reply(cmd))
    return None


def _reflex_reply(cmd: str) -> str | None:
    now = datetime.now()
    hour = now.strftime("%I").lstrip("0")
    # Written the way it's said ("8 29 PM", "8 o'clock") so the voice reads it naturally.
    clock = f"{hour} o'clock" if now.minute == 0 else f"{hour} {now:%M} {now:%p}".replace(" 0", " oh ")
    match cmd:
        case "stop":
            return None
        case "time":
            return _pick(f"It's {clock}.", f"{clock} right now.", f"Just about {clock}.")
        case "date":
            return _pick(f"It's {now:%A}, {now.day} {now:%B}.", f"Today is {now:%A} the {now.day}.")
        case "mute":
            return _pick("Okay, I'll stop listening. Press the hotkey to wake me.", "Going quiet.")
        case "offline_on":
            return _pick("Offline mode on. Everything stays on the laptop now.", "Done, I'm fully offline.")
        case "offline_off":
            return _pick("Back online.", "Online mode on.")
    return None


class ThinkFilter:
    """Removes <think>...</think> blocks from a stream (some models reason out loud)."""

    def __init__(self):
        self.buf = ""
        self.inside = False

    def push(self, text: str) -> str:
        self.buf += text
        out = ""
        while self.buf:
            if self.inside:
                end = self.buf.find("</think>")
                if end < 0:
                    self.buf = self.buf[-8:]
                    return out
                self.buf = self.buf[end + 8 :]
                self.inside = False
            else:
                start = self.buf.find("<think>")
                if start < 0:
                    keep = 0
                    for k in range(1, min(7, len(self.buf) + 1)):
                        if "<think>".startswith(self.buf[-k:]):
                            keep = k
                    out += self.buf[: len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep :]
                    return out
                out += self.buf[:start]
                self.buf = self.buf[start + 7 :]
                self.inside = True
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.inside else self.buf), ""
        return out


class CloudUnavailable(Exception):
    pass


class GroqBrain:
    def __init__(self, cfg: Config):
        import httpx

        self.cfg = cfg.brain
        self.key = os.environ.get("GROQ_API_KEY", "").strip()
        self._client = httpx.Client(
            timeout=httpx.Timeout(20.0, connect=cfg.brain.cloud_timeout_s),
            headers={"Authorization": f"Bearer {self.key}"},
        )
        self._skip_until: dict[str, float] = {}
        self._offline_until = 0.0

    @property
    def available(self) -> bool:
        return bool(self.key) and time.monotonic() > self._offline_until

    def warm_up(self):
        """Open the connection early so the first question skips the handshake."""
        if not self.key:
            return
        try:
            self._client.get("https://api.groq.com/openai/v1/models", timeout=3)
        except Exception as e:  # noqa: BLE001
            log.info("groq warm-up failed: %s", e)

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        import httpx

        if not self.key:
            raise CloudUnavailable("no GROQ_API_KEY")
        last_err = "no model"
        for model in self.cfg.groq_models:
            if time.monotonic() < self._skip_until.get(model, 0):
                continue
            body = {
                "model": model,
                "messages": messages,
                "stream": True,
                "max_tokens": self.cfg.max_tokens,
                "temperature": self.cfg.temperature,
            }
            try:
                with self._client.stream("POST", self.cfg.groq_url, json=body) as r:
                    if r.status_code == 429:
                        wait = float(r.headers.get("retry-after", 60))
                        self._skip_until[model] = time.monotonic() + wait
                        last_err = f"{model} rate limited"
                        log.warning(last_err)
                        continue
                    if r.status_code >= 400:
                        last_err = f"{model} HTTP {r.status_code}: {r.read()[:200]!r}"
                        log.warning(last_err)
                        continue
                    started = False
                    for line in r.iter_lines():
                        if cancel.is_set():
                            return
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                        if delta:
                            started = True
                            yield delta
                    if started:
                        return
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as e:
                self._offline_until = time.monotonic() + 30
                raise CloudUnavailable(f"network: {e}") from e
        raise CloudUnavailable(last_err)


class LocalBrain:
    """Qwen3 on the laptop through OpenVINO GenAI. Loads in the background."""

    def __init__(self, cfg: Config):
        self.cfg = cfg.brain
        self.path = cfg.model_path(cfg.brain.local_model_dir)
        self._pipe = None
        self._ready = threading.Event()
        self._error: str | None = None

    @property
    def installed(self) -> bool:
        return self.path.exists()

    def load_async(self):
        threading.Thread(target=self._load, daemon=True, name="local-brain-load").start()

    def _load(self):
        if not self.installed:
            self._error = f"local model not found at {self.path}"
            self._ready.set()
            return
        try:
            import openvino_genai as ov_genai

            t = time.perf_counter()
            try:
                self._pipe = ov_genai.LLMPipeline(str(self.path), self.cfg.local_device)
            except Exception as e:  # noqa: BLE001
                log.warning("local brain on %s failed (%s), using CPU", self.cfg.local_device, e)
                self._pipe = ov_genai.LLMPipeline(str(self.path), "CPU")
            log.info("local brain ready in %.1fs", time.perf_counter() - t)
        except Exception as e:  # noqa: BLE001
            self._error = str(e)
            log.warning("local brain unavailable: %s", e)
        finally:
            self._ready.set()

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        if not self._ready.is_set():
            self._load()
        if self._pipe is None:
            raise RuntimeError(self._error or "local brain unavailable")
        import openvino_genai as ov_genai

        msgs = [dict(m) for m in messages]
        msgs[-1]["content"] += " /no_think"  # Qwen3: answer directly, skip reasoning
        prompt = self._pipe.get_tokenizer().apply_chat_template(msgs, add_generation_prompt=True)
        gen = ov_genai.GenerationConfig()
        gen.max_new_tokens = self.cfg.max_tokens
        gen.do_sample = True
        gen.temperature = 0.7
        gen.top_p = 0.9

        q: queue.Queue[str | None] = queue.Queue()
        stop = getattr(ov_genai, "StreamingStatus", None)

        def on_token(sub: str):
            q.put(sub)
            if cancel.is_set():
                return stop.CANCEL if stop else True
            return stop.RUNNING if stop else False

        def run():
            try:
                self._pipe.generate(prompt, gen, on_token)
            finally:
                q.put(None)

        threading.Thread(target=run, daemon=True).start()
        while (piece := q.get()) is not None:
            yield piece


class Brain:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cloud = GroqBrain(cfg)
        self.local = LocalBrain(cfg)
        self.offline_only = cfg.brain.offline_only
        self.history: list[dict] = []
        self.last_lane = ""
        if cfg.brain.preload_local and self.local.installed:
            self.local.load_async()

    def warm_up(self):
        threading.Thread(target=self.cloud.warm_up, daemon=True).start()

    def remember(self, user: str, reply: str):
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
        self.history = self.history[-2 * self.cfg.brain.history_turns :]

    def stream(self, text: str, cancel: threading.Event) -> Iterator[str]:
        offline = self.offline_only or not self.cloud.available
        msgs = [{"role": "system", "content": system_prompt(self.cfg.user_name, offline)}]
        msgs += self.history + [{"role": "user", "content": text}]
        think = ThinkFilter()
        if not offline:
            try:
                got_any = False
                for piece in self.cloud.stream(msgs, cancel):
                    got_any = True
                    self.last_lane = "cloud"
                    if out := think.push(piece):
                        yield out
                if got_any or cancel.is_set():
                    if tail := think.flush():
                        yield tail
                    return
            except CloudUnavailable as e:
                log.info("cloud unavailable (%s), answering locally", e)
        self.last_lane = "local"
        try:
            for piece in self.local.stream(msgs, cancel):
                if out := think.push(piece):
                    yield out
            if tail := think.flush():
                yield tail
        except Exception as e:  # noqa: BLE001
            log.error("local brain failed: %s", e)
            yield _pick(
                "I can't reach my brain right now. Check the internet or the Groq key, and set up the offline model.",
                "Sorry, I'm offline and my local brain isn't set up yet.",
            )
