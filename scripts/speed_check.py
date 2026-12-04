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
from friday.voice import Voice  # noqa: E402


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    n = int(len(x) * dst / src)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def main() -> int:
    cfg = config.load()
    t = time.perf_counter()
    voice = Voice(cfg)
    print(f"voice loaded      {time.perf_counter() - t:5.2f}s")
    t = time.perf_counter()
    ears = Ears(cfg)
    print(f"ears loaded       {time.perf_counter() - t:5.2f}s")

    # A different voice plays "the user", so we're not testing FRIDAY against itself.
    sr = voice.sample_rate

    def user_says(text):
        return resample(voice.say(text, speaker="am_adam"), sr, MIC_RATE)

    silence = lambda s: np.zeros(int(MIC_RATE * s), dtype=np.float32)  # noqa: E731
    audio = np.concatenate(
        [silence(0.5), user_says("Hey Friday!"), silence(0.4),
         user_says("What's the weather like in Delhi tomorrow?"), silence(1.2)]
    )
    audio += np.random.default_rng(0).normal(0, 0.003, len(audio)).astype(np.float32)

    woke_at = None
    heard = None
    stt_ms = None
    for i in range(0, len(audio), MIC_BLOCK):
        chunk = audio[i : i + MIC_BLOCK]
        if woke_at is None:
            if ears.wake.feed(chunk):
                woke_at = i / MIC_RATE
                ears.vad.reset()
            continue
        for seg in ears.vad.feed(chunk):
            t = time.perf_counter()
            heard = ears.stt.transcribe(seg)
            stt_ms = (time.perf_counter() - t) * 1000
            break
        if heard:
            break

    print(f"wake word         {'heard at %.2fs' % woke_at if woke_at else 'NOT HEARD'}")
    print(f"speech to text    {heard!r} in {stt_ms or 0:.0f}ms")

    sentence = "Delhi looks warm tomorrow, around twenty eight degrees with a bit of haze."
    t = time.perf_counter()
    out = voice.say(sentence)
    tts_ms = (time.perf_counter() - t) * 1000
    print(f"voice             {len(out) / sr:.1f}s of speech made in {tts_ms:.0f}ms")
    ok = bool(woke_at and heard)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
