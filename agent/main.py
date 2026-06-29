"""CLI entrypoint: a REPL that shares one turn session with the web panel.

Stdin routing (the tricky part)
-------------------------------
There is exactly ONE reader on stdin for the whole session — a background task
that pushes each line onto an asyncio queue. A single consumer then routes each
line based on state:

* If an approval is pending and the resolver reads stdin, the line is the answer
  to that approval (there is at most one pending approval at a time, because the
  loop awaits the gate before issuing the next call).
* Otherwise the line is submitted to the shared :class:`AgentSession` as a new
  user turn (or exits).

This avoids two `input()` calls racing on the same stdin, which is the classic
bug when a blocking prompt and a REPL coexist.

Co-equal with the web panel
---------------------------
Turns are not run here; they are submitted to the session, which serializes
terminal- and web-originated turns through one worker. Assistant replies are
printed by subscribing to the same event bus the web panel uses — so a turn
typed in the browser prints its answer here too, and vice versa.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from agent import db
from agent.config import load_config
from agent.events import EventBus
from agent.mcp_client import connect_servers
from agent.model import build_model
from agent.resolver import Decision, TerminalResolver, WebResolver
from agent.server import run_panel
from agent.session import AgentSession

log = logging.getLogger("agent.main")

_APPROVE_WORDS = {"y", "yes", "approve", "ok", "allow"}
_ALWAYS_WORDS = {"a", "always"}
_EXIT_WORDS = {"exit", "quit"}


def _decision_from_line(line: str) -> Decision:
    answer = line.lower()
    if answer in _ALWAYS_WORDS:
        return Decision.APPROVE_ALWAYS
    if answer in _APPROVE_WORDS:
        return Decision.APPROVE_ONCE
    return Decision.DENY


async def _amain() -> None:
    config = load_config()
    bus = EventBus()
    await db.init_db("agent.db")
    db.set_event_bus(bus)  # log_episode now also pushes to SSE subscribers
    registry = await connect_servers(config)

    # Co-equal approvals: ONE resolver instance, shared by the terminal input
    # loop and the web panel. "web" => panel only; "terminal"/"both" => the
    # terminal announces + reads y/a/n, and the panel can still resolve the same
    # instance (whichever surface answers first wins).
    resolver = WebResolver() if config.resolver_kind == "web" else TerminalResolver(db)
    model = build_model(config)

    # One turn at a time, fed by both surfaces.
    session = AgentSession(registry, db, resolver, config, model, bus)
    session.start()

    web_server = (
        await run_panel(db, resolver, registry, config, bus, session)
        if config.web_enabled
        else None
    )

    log.info("Connected tools: %s", ", ".join(registry.tools) or "(none)")
    surfaces = []
    if config.web_enabled:
        surfaces.append(f"web panel http://127.0.0.1:{config.web_port}")
    if config.resolver_kind != "web":
        surfaces.append("terminal [y]es / [a]lways / [N]o")
    print(
        "Personal agent ready — chat here or in the "
        + " and ".join(surfaces or ["terminal"])
        + ". Type a request, or 'exit' to quit.",
        file=sys.stderr,
    )
    if config.web_enabled:
        if config.auth_token:
            print(
                "Panel auth: ON (token required). Expose to your devices with "
                f"`tailscale serve {config.web_port}` — NOT `tailscale funnel`.",
                file=sys.stderr,
            )
        else:
            print(
                "Panel auth: OFF — loopback only. Set AGENT_PANEL_TOKEN before "
                "exposing it via Tailscale. See HOSTING_SETUP.md.",
                file=sys.stderr,
            )

    queue: "asyncio.Queue[str | None]" = asyncio.Queue()

    async def reader() -> None:
        """The single stdin reader for the whole session."""
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if line == "":  # EOF
                await queue.put(None)
                return
            await queue.put(line.rstrip("\n"))

    async def printer() -> None:
        """Print assistant replies (and web-typed messages) from the shared bus."""
        async with bus.subscribe() as events:
            while True:
                event = await events.get()
                kind = event.get("kind")
                if kind == "turn_complete":
                    print(f"\n{event['payload'].get('text', '')}\n", flush=True)
                elif kind == "turn_error":
                    print(f"\n[turn failed: {event['payload'].get('error')}]\n",
                          file=sys.stderr, flush=True)
                elif kind == "user_msg" and event["payload"].get("source") == "web":
                    # Show messages typed in the browser so the terminal stays in sync.
                    print(f"\n[web] {event['payload'].get('text', '')}",
                          file=sys.stderr, flush=True)

    reader_task = asyncio.create_task(reader())
    printer_task = asyncio.create_task(printer())

    try:
        while True:
            line = await queue.get()
            if line is None:
                break
            line = line.strip()

            # An approval is pending and answerable on stdin: this line is the answer.
            pending = resolver.pending_ids()
            if pending and getattr(resolver, "reads_stdin", False):
                await resolver.resolve(pending[0], _decision_from_line(line))
                continue

            if line.lower() in _EXIT_WORDS:
                break
            if not line:
                continue

            # New turn (queues behind any in-flight turn — co-equal with the web).
            await session.submit(line, "terminal")
    finally:
        reader_task.cancel()
        printer_task.cancel()
        await session.aclose()
        if web_server is not None:
            await web_server.stop()
        await registry.aclose()
        await db.close_db()
        db.set_event_bus(None)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
