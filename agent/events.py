"""In-memory pub/sub event bus for live UI push.

The agent publishes to this bus at the exact point it logs an episode (see
``db.log_episode``); SSE clients subscribe to receive the live stream. The DB
stays the source of truth — the bus is push-only and carries no durability. On
(re)connect, clients backfill from the ``episodes`` table, then attach here for
new events. No polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, AsyncIterator

log = logging.getLogger("agent.events")


class EventBus:
    """Fan-out async pub/sub. One unbounded queue per live subscriber."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    async def publish(self, event: dict[str, Any]) -> None:
        """Deliver ``event`` to every current subscriber (never blocks)."""
        for queue in list(self._subscribers):
            # Unbounded queues -> put_nowait never raises QueueFull here. A
            # disconnected subscriber is removed by its own subscribe() finally.
            queue.put_nowait(event)

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator["asyncio.Queue[dict[str, Any]]"]:
        """Yield a queue receiving all events published while subscribed."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)
