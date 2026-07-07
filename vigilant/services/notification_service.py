import asyncio
from typing import Any

from fastapi import WebSocket

from vigilant.utilities.logger import setup_logging

logger = setup_logging()


class NotificationService:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)
        logger.info("WebSocket client connected (%s total)", len(self._connections))

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)
        logger.info("WebSocket client disconnected (%s total)", len(self._connections))

    async def broadcast(self, message_type: str, payload: dict[str, Any]) -> None:
        if not self._connections:
            return

        message = {"type": message_type, "payload": payload}
        dead_connections: list[WebSocket] = []

        async with self._lock:
            clients = list(self._connections)

        for websocket in clients:
            try:
                await websocket.send_json(message)
            except Exception:
                dead_connections.append(websocket)

        for websocket in dead_connections:
            await self.disconnect(websocket)

    def play_alert_sound(self) -> None:
        print("\a", end="", flush=True)
