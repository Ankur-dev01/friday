# FRIDAY

A private voice companion for your Windows laptop. Say **"Hey Friday"**, talk normally, and it answers out loud in about a second.

This is **Phase 0**: the voice loop. FRIDAY listens, understands, thinks and talks back, with a glowing orb on screen. Controlling apps, files and music comes in Phase 1.

## How it works

```
mic ─► "Hey Friday" ─► speech detector ─► speech to text ─► brain ─► voice ─► speaker
        (on laptop)      (on laptop)        (on laptop)       │        (on laptop)
                                                              ├─ reflex: instant fixed commands
                                                              ├─ Groq free tier (cloud, fastest)
                                                              └─ Qwen3 4B on Intel Arc (offline)
```

| Part | What it uses | Where it runs |
|---|---|---|
| Wake word | sherpa-onnx keyword spotter, "HEY FRIDAY" (no training needed) | Laptop |
| Speech detection | Silero VAD | Laptop |
| Speech to text | NVIDIA Parakeet TDT 0.6B v3 (int8) | Laptop |
| Brain | Groq free tier (Llama 3.3 70B, then Llama 3.1 8B) | Cloud, text only |
| Offline brain | Qwen3 4B int4 via OpenVINO on the Arc graphics | Laptop |
| Voice | Microsoft neural voice `en-US-AndrewMultilingualNeural` (free, no key) | Cloud, reply text only |
| Offline voice | Kokoro v1.0, male voice `am_michael` | Laptop |
| Orb | Tauri window, talks to the core over `ws://127.0.0.1:8765` | Laptop |

Your voice never leaves the laptop. Only the text of what you said goes to Groq, and only FRIDAY's reply text goes to Microsoft to be spoken. In offline mode nothing goes anywhere.

## Setup (Windows)

```powershell
git clone <this repo> friday
cd friday
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

That installs Python 3.12 if needed, the libraries, and downloads the models (about 3.3 GB total). Then:

1. Optional: get a free Groq key at https://console.groq.com/keys and put it in `.env`. Without it FRIDAY uses the offline brain.
2. Optional: download `friday-overlay.exe` from the latest "build orb overlay" GitHub Actions run and put it in `bin\`. FRIDAY starts it automatically.
3. Start: `scripts\start.ps1`

## Using it

- **"Hey Friday"** then your question. You hear a soft chime when it's listening.
- After it answers, just keep talking for 5 seconds; no need to say "Hey Friday" again.
- Say **"Hey Friday"** while it's talking to interrupt.
- **"Stop"**, **"what time is it"**, **"go offline"**, **"go online"**, **"go to sleep"** are instant.
- **Ctrl+Alt+F** or double-click the orb mutes the microphone.
- `scripts\start.ps1 --text` lets you type instead of talk. `--offline` forces offline mode. `--devices` lists microphones.

Settings live in `config.toml` (copied from `config.example.toml`): voice, wake sensitivity, pause length, which models to use.

## Picking a voice

```powershell
.\.venv\Scripts\python.exe scripts\voices.py
```

Plays the same line in several male voices. Put the one you like in `config.toml` as `edge_voice`.

## Checking speed

```powershell
.\.venv\Scripts\python.exe scripts\speed_check.py
```

It plays "Hey Friday, what's the weather like in Delhi tomorrow?" through the whole pipeline without a microphone and prints how long each step takes. When running normally, every reply logs a line like `timing: heard 140ms  first_token(cloud) 380ms  first_audio 620ms`, counted from the moment you stopped talking.

## Safety

`friday/safety.py` is the gate every computer action will pass through from Phase 1. The AI can only propose actions; this fixed code decides: green runs, amber is said back first, red needs a clear yes, black (formatting drives, registry edits, system folders, permanent deletes) is blocked outright. Unknown actions count as red. FRIDAY runs as your normal user, never as administrator.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```
