"""Start FRIDAY.

    python -m friday             normal voice mode
    python -m friday --text      type instead of talking (handy for testing)
    python -m friday --devices   list microphones and speakers
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="friday")
    p.add_argument("--text", action="store_true", help="type requests instead of speaking")
    p.add_argument("--devices", action="store_true", help="list audio devices and exit")
    p.add_argument("--offline", action="store_true", help="never use the cloud brain")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0

    cfg = config.load()
    if args.offline:
        cfg.brain.offline_only = True
        cfg.voice.engine = "kokoro"

    missing = [
        d
        for d in (cfg.wake.model_dir, cfg.ears.stt_model_dir, cfg.ears.vad_model, cfg.voice.model_dir)
        if not cfg.model_path(d).exists()
    ]
    if missing:
        print("Models missing:", ", ".join(missing))
        print("Run:  python -m friday.setup_models")
        return 1

    _launch_overlay(cfg)
    from .app import Friday

    app = Friday(cfg, use_mic=not args.text)
    if args.text:
        print("Type to FRIDAY (empty line to quit).")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                break
            app.handle(line).join()
            app.speaker.wait(30)
        return 0
    app.run()
    return 0


def _launch_overlay(cfg) -> None:
    import subprocess

    exe = config.ROOT / cfg.overlay.exe
    if cfg.overlay.enabled and exe.exists():
        subprocess.Popen([str(exe)], close_fds=True)


if __name__ == "__main__":
    sys.exit(main())
