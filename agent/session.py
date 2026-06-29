"""Shared turn coordinator: one turn at a time, from any input surface.

Both the terminal REPL and the web panel feed user messages into a single
:class:`AgentSession`. A lone worker task pops messages off a queue and runs
each turn to completion before starting the next.

Why serialize? The permission gate assumes at most one pending approval at a
time (the loop awaits the gate before issuing the next call). Running two turns
concurrently would interleave approvals and corrupt that invariant. Serializing
keeps the gate semantics intact while still letting either surface submit at any
time — submissions just queue behind the running turn.

Approvals are already co-equal without anything special here: both surfaces hold
the *same* resolver instance, so a pending approval can be answered from the
terminal (type y/a/n) or the web panel (click) — whichever happens first wins.

The worker never talks to a surface directly. It publishes ``turn_complete`` /
``turn_error`` to the event bus; the terminal printer and the web UI both
observe that stream, so a turn typed in one place shows its answer in both.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from agent.loop import run_turn

if TYPE_CHECKING:
    from agent.config import Config
    from agent.events import EventBus
    from agent.mcp_client import ToolRegistry
    from agent.model import ChatModel
    from agent.resolver import Resolver

log = logging.getLogger("agent.session")


class AgentSession:
    """Serializes turns from every surface through one worker task."""

    def __init__(
        self,
        registry: "ToolRegistry",
        db: Any,
        resolver: "Resolver",
        config: "Config",
        model: "ChatModel",
        bus: "EventBus",
    ) -> None:
        self._registry = registry
        self._db = db
        self.resolver = resolver  # public: the web panel resolves on this instance
        self._config = config
        self._model = model
        self._bus = bus
        self._queue: "asyncio.Queue[tuple[str, str]]" = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._current: tuple[str, str] | None = None  # (text, source) in flight

    def start(self) -> None:
        """Launch the worker (idempotent)."""
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="agent-session")

    @property
    def busy(self) -> bool:
        return self._current is not None

    def depth(self) -> int:
        """Turns waiting plus the one in flight (for a 'queued' badge)."""
        return self._queue.qsize() + (1 if self._current is not None else 0)

    async def submit(self, text: str, source: str) -> None:
        """Enqueue a user message from ``source`` ("terminal" | "web" | ...)."""
        await self._queue.put((text, source))

    async def _run(self) -> None:
        while True:
            text, source = await self._queue.get()
            self._current = (text, source)
            try:
                result = await run_turn(
                    text,
                    self._registry,
                    self._db,
                    self.resolver,
                    self._config,
                    self._model,
                    source,
                )
                await self._bus.publish(
                    {"kind": "turn_complete", "payload": {"text": result, "source": source}}
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never let one bad turn kill the worker
                log.exception("turn failed")
                await self._bus.publish(
                    {
                        "kind": "turn_error",
                        "payload": {"source": source, "error": str(exc)},
                    }
                )
            finally:
                self._current = None
                self._queue.task_done()

    async def aclose(self) -> None:
        """Stop the worker and await it (clean shutdown, no orphaned task)."""
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
