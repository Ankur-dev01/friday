"""Plays the same line in several natural male voices so you can pick FRIDAY's.

    python scripts/voices.py                 play all
    python scripts/voices.py en-GB-RyanNeural   play one
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from friday.voice import EdgeVoice  # noqa: E402

VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-ChristopherNeural",
    "en-US-GuyNeural",
    "en-GB-RyanNeural",
    "en-IN-PrabhatNeural",
]
LINE = (
    "Hey Ankur, rough day? You sounded a bit tired earlier. "
    "Want me to put on something calm, or should we just talk for a minute?"
)


def main() -> int:
    import sounddevice as sd

    voices = sys.argv[1:] or VOICES
    tts = EdgeVoice(voices[0], rate="+4%", first_timeout=30)
    for i, v in enumerate(voices, 1):
        t = time.perf_counter()
        audio = tts.say(LINE, voice=v)
        print(f"{i}. {v}  (ready in {time.perf_counter() - t:.2f}s)")
        sd.play(audio, tts.sample_rate)
        sd.wait()
        time.sleep(0.6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
