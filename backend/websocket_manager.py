"""Fault-tolerant WebSocket connection groups."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from fastapi import WebSocket


class WebSocketManager:
    def __init__(self) -> None:
        self.groups: dict[str, set[WebSocket]] = defaultdict(set)

    async def connect(self, channel: str, socket: WebSocket) -> None:
        await socket.accept()
        self.groups[channel].add(socket)

    def disconnect(self, channel: str, socket: WebSocket) -> None:
        self.groups[channel].discard(socket)

    async def broadcast(self, channel: str, message: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for socket in tuple(self.groups[channel]):
            try:
                await socket.send_json(message)
            except Exception:
                stale.append(socket)
        for socket in stale:
            self.disconnect(channel, socket)


manager = WebSocketManager()

