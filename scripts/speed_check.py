"""Checks the whole voice pipeline without a microphone and reports how fast each part is.

It makes FRIDAY's own voice say "Hey Friday ... what time is it", then runs that audio
through the wake word, speech detector and speech to text, and times the voice too.

    python scripts/speed_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from friday import config  # noqa: E402
from friday.audio import MIC_BLOCK, MIC_RATE  # noqa: E402
from friday.ears import Ears  # noqa: E402
from friday.voice import EdgeVoice, KokoroVoice, PiperVoice  # noqa: E402


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    n = int(len(x) * dst / src)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


SENTENCES = [
    "Sure, give me a second.",
    "Delhi looks warm tomorrow, around twenty eight degrees with a bit of haze.",
    "Rough day, huh? Want to talk about it?",
    "That's a great idea, let's do it.",
    "Honestly, I'd take a short break first.",
]


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1000


def main() -> int:
    cfg = config.load()
    kokoro, ms = timed(lambda: KokoroVoice(cfg))
    print(f"kokoro loaded     {ms / 1000:5.2f}s")
    ears, ms = timed(lambda: Ears(cfg))
    print(f"ears loaded       {ms / 1000:5.2f}s")

    def user_says(text):  # a different voice plays "the user"
        return resample(kokoro.say(text, speaker="am_adam"), 24_000, MIC_RATE)

    silence = lambda s: np.zeros(int(MIC_RATE * s), dtype=np.float32)  # noqa: E731
    audio = np.concatenate(
        [silence(0.5), user_says("Hey Friday!"), silence(0.4),
         user_says("What's the weather like in Delhi tomorrow?"), silence(1.2)]
    )
    audio += np.random.default_rng(0).normal(0, 0.003, len(audio)).astype(np.float32)

    woke_at = heard = stt_ms = None
    for i in range(0, len(audio), MIC_BLOCK):
        chunk = audio[i : i + MIC_BLOCK]
        if woke_at is None:
            if ears.wake.feed(chunk):
                woke_at = i / MIC_RATE
                ears.vad.reset()
            continue
        for seg in ears.vad.feed(chunk):
            heard, stt_ms = timed(lambda: ears.stt.transcribe(seg))
            break
        if heard:
            break
    print(f"wake word         {'heard at %.2fs' % woke_at if woke_at else 'NOT HEARD'}")
    print(f"speech to text    {heard!r} in {stt_ms or 0:.0f}ms")

    print("\nvoices (time until the first sound can play):")
    s = SENTENCES[1]
    out, ms = timed(lambda: kokoro.say(s))
    print(f"  kokoro (offline)  {ms:5.0f}ms for {len(out) / 24000:.1f}s of speech")
    try:
        piper = PiperVoice(cfg)
        out, ms = timed(lambda: piper.say(s))
        print(f"  piper  (offline)  {ms:5.0f}ms for {len(out) / 24000:.1f}s of speech")
    except Exception as e:  # noqa: BLE001
        print(f"  piper  (offline)  unavailable: {e}")
    try:
        edge = EdgeVoice(cfg.voice.edge_voice, cfg.voice.edge_rate, first_timeout=10)
        _, ms = timed(lambda: edge.say("Hi."))
        print(f"  online first connection {ms:5.0f}ms")
        firsts = []
        for sent in SENTENCES:
            t = time.perf_counter()
            for _piece in edge.stream(sent):
                firsts.append((time.perf_counter() - t) * 1000)
                break
        print("  online first sound per sentence: " + ", ".join(f"{x:.0f}ms" for x in firsts))
    except Exception as e:  # noqa: BLE001
        print(f"  online voice unavailable: {e}")

    ok = bool(woke_at and heard)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
