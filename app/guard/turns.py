"""In-process registry of cancellable turns (`POST /chat/cancel`).

A turn is one process's concern: in-flight requests live in the event loop that
started them. If the chatbot runs several replicas behind a load balancer, a
cancel must reach the replica holding the stream; with one replica (the default
compose) this registry is sufficient, and a miss is a no-op rather than an error.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Final


class TurnRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns: dict[str, asyncio.Event] = {}

    def register(self, turn_id: str) -> asyncio.Event:
        event = asyncio.Event()
        with self._lock:
            self._turns[turn_id] = event
        return event

    def unregister(self, turn_id: str) -> None:
        with self._lock:
            self._turns.pop(turn_id, None)

    def cancel(self, turn_id: str) -> bool:
        with self._lock:
            event = self._turns.get(turn_id)
        if event is None:
            return False
        event.set()
        return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


REGISTRY: Final = TurnRegistry()
