"""Run the panel's uvicorn server as an asyncio task beside the agent loop.

This is the fiddly part (shared event loop, clean concurrent shutdown). The
pattern: create the server, run ``serve()`` as a task, wait for ``started``,
and shut down by flipping ``should_exit`` and awaiting the task.

Hard safety constraint: the panel binds to loopback ONLY. This is a control
surface that can authorize side-effecting tool calls, so binding it to
``0.0.0.0`` would expose that authority to the whole network. We refuse any
non-loopback host and intentionally provide no port-forward convenience. For
remote (phone) access, put Tailscale at the NETWORK layer and bind nothing new.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import uvicorn

from agent.web import create_app

log = logging.getLogger("agent.server")

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _require_loopback(host: str) -> None:
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing to bind the web panel to {host!r}: loopback only. This "
            "surface can authorize side-effecting actions. For remote access use "
            "Tailscale at the network layer — do not bind 0.0.0.0 or add a "
            "port-forward."
        )


class WebServer:
    """A uvicorn server running on the current event loop, started/stopped async."""

    def __init__(self, app: Any, host: str = "127.0.0.1", port: int = 8765) -> None:
        _require_loopback(host)
        self._config = uvicorn.Config(
            app, host=host, port=port, log_level="warning", lifespan="off"
        )
        self._server = uvicorn.Server(self._config)
        self._task: asyncio.Task | None = None

    async def start(self) -> int:
        """Start serving; return the bound port (handles port 0 / ephemeral)."""
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(500):  # ~10s ceiling
            if self._server.started:
                break
            if self._task.done():
                self._task.result()  # re-raise a startup failure
            await asyncio.sleep(0.02)
        else:
            raise RuntimeError("web server did not start within timeout")
        return self.port

    @property
    def port(self) -> int:
        return self._server.servers[0].sockets[0].getsockname()[1]

    async def stop(self) -> None:
        """Signal shutdown and await the serve task (clean, no orphaned task)."""
        self._server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5)
            except asyncio.TimeoutError:
                log.warning("web server did not stop within timeout; cancelling")
                self._task.cancel()


async def run_panel(
    db: Any, resolver: Any, registry: Any, config: Any, bus: Any, session: Any = None
) -> WebServer:
    """Build the panel app and start its server. Returns the running WebServer."""
    app = create_app(db, resolver, registry, config, bus, session)
    server = WebServer(app, host="127.0.0.1", port=config.web_port)
    port = await server.start()
    log.info("control panel on http://127.0.0.1:%d", port)
    return server
