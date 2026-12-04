"""Download the models FRIDAY needs (about 920 MB, plus 2.5 GB for the offline brain).

    python -m friday.setup_models            speech models only
    python -m friday.setup_models --local    also the offline Qwen3 brain
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .config import MODELS_DIR

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ARCHIVES = {
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01": f"{BASE}/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8": f"{BASE}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    "vits-piper-en_US-ryan-medium": f"{BASE}/tts-models/vits-piper-en_US-ryan-medium.tar.bz2",
}
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = {
    "silero_vad.onnx": f"{BASE}/asr-models/silero_vad.onnx",
    "kokoro-v1.0/kokoro-v1.0.onnx": f"{KOKORO}/kokoro-v1.0.onnx",
    "kokoro-v1.0/voices-v1.0.bin": f"{KOKORO}/voices-v1.0.bin",
}
LOCAL_BRAIN_REPO = "OpenVINO/Qwen3-4B-int4-ov"


def _progress(name: str):
    def hook(blocks, block_size, total):
        if total > 0:
            pct = min(100, blocks * block_size * 100 // total)
            print(f"\r  {name}: {pct}%", end="", flush=True)

    return hook


def _download(url: str, dest: Path, name: str):
    urllib.request.urlretrieve(url, dest, _progress(name))
    print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true", help="also download the offline brain")
    args = p.parse_args(argv)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, url in FILES.items():
        if not (MODELS_DIR / name).exists():
            (MODELS_DIR / name).parent.mkdir(parents=True, exist_ok=True)
            _download(url, MODELS_DIR / name, name)

    for name, url in ARCHIVES.items():
        if (MODELS_DIR / name).exists():
            print(f"  {name}: already there")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "model.tar.bz2"
            _download(url, archive, name)
            print(f"  unpacking {name}...")
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            shutil.move(str(Path(tmp) / name), MODELS_DIR / name)

    if args.local:
        from huggingface_hub import snapshot_download

        dest = MODELS_DIR / LOCAL_BRAIN_REPO.split("/")[1]
        print(f"  downloading offline brain {LOCAL_BRAIN_REPO} (about 2.5 GB)...")
        snapshot_download(LOCAL_BRAIN_REPO, local_dir=dest)

    print("All models ready in", MODELS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
