"""Tells the on-screen orb what FRIDAY is doing, over a local-only WebSocket."""

from __future__ import annotations

import asyncio
import json
import logging
import threading

log = logging.getLogger("friday.overlay")


class OverlayBridge:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host, self.port = host, port
        self._clients: set = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._state = {"state": "idle", "level": 0.0, "text": ""}

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="overlay-ws").start()

    def _run(self):
        import websockets

        async def handler(ws):
            self._clients.add(ws)
            try:
                await ws.send(json.dumps(self._state))
                async for msg in ws:  # the orb can send commands back
                    if msg == "mute":
                        self.on_command("mute")
            finally:
                self._clients.discard(ws)

        async def main():
            self._loop = asyncio.get_running_loop()
            async with websockets.serve(handler, self.host, self.port):
                log.info("overlay bridge on ws://%s:%d", self.host, self.port)
                await asyncio.Future()

        try:
            asyncio.run(main())
        except OSError as e:
            log.warning("overlay bridge could not start: %s", e)

    def on_command(self, cmd: str):  # replaced by the app
        pass

    def send(self, state: str | None = None, level: float | None = None, text: str | None = None):
        if state is not None:
            self._state["state"] = state
        if level is not None:
            self._state["level"] = round(min(1.0, level), 3)
        if text is not None:
            self._state["text"] = text[-200:]
        if not self._loop or not self._clients:
            return
        payload = json.dumps(self._state)

        async def broadcast():
            for ws in list(self._clients):
                try:
                    await ws.send(payload)
                except Exception:  # noqa: BLE001
                    self._clients.discard(ws)

        asyncio.run_coroutine_threadsafe(broadcast(), self._loop)
