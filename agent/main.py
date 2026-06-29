"""CLI entrypoint: a REPL with concurrent approval handling.

Stdin routing (the tricky part)
-------------------------------
There is exactly ONE reader on stdin for the whole session — a background task
that pushes each line onto an asyncio queue. A single consumer then routes each
line based on state:

* If a turn is in flight, the line is the answer to the current approval prompt
  (there is at most one pending approval at a time, because the loop awaits the
  gate before issuing the next call).
* Otherwise the line starts a new turn (or exits).

This avoids two `input()` calls racing on the same stdin, which is the classic
bug when a blocking prompt and a REPL coexist.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from agent import db
from agent.config import load_config
from agent.events import EventBus
from agent.loop import run_turn
from agent.mcp_client import connect_servers
from agent.model import build_model
from agent.resolver import Decision, TerminalResolver, WebResolver
from agent.server import run_panel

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

    # Same Resolver protocol either way — this is the whole M1.5 payoff: the
    # approval surface is injected here; loop.py and gate.py are untouched.
    resolver = WebResolver() if config.resolver_kind == "web" else TerminalResolver(db)
    model = build_model(config)

    web_server = await run_panel(db, resolver, registry, config, bus) if config.web_enabled else None

    log.info("Connected tools: %s", ", ".join(registry.tools) or "(none)")
    if config.resolver_kind == "web":
        mode = f"approvals in the web panel at http://127.0.0.1:{config.web_port}"
    else:
        mode = "approvals in the terminal [y]es / [a]lways / [N]o"
    print(f"Personal agent ready — {mode}. Type a request, or 'exit' to quit.",
          file=sys.stderr)

    queue: "asyncio.Queue[str | None]" = asyncio.Queue()

    async def reader() -> None:
        """The single stdin reader for the whole session."""
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if line == "":  # EOF
                await queue.put(None)
                return
            await queue.put(line.rstrip("\n"))

    reader_task = asyncio.create_task(reader())
    turn_task: asyncio.Task | None = None

    def _print_result(task: asyncio.Task) -> None:
        try:
            print(f"\n{task.result()}\n", flush=True)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("turn failed")

    try:
        while True:
            line = await queue.get()
            if line is None:
                break
            line = line.strip()

            if turn_task is not None and not turn_task.done():
                # A turn is running: route the line based on resolver type.
                pending = resolver.pending_ids()
                if pending and resolver.reads_stdin:
                    await resolver.resolve(pending[0], _decision_from_line(line))
                elif pending:
                    print("(approval pending — answer it in the web panel)",
                          file=sys.stderr)
                else:
                    print("(busy — finishing previous request)", file=sys.stderr)
                continue

            if line.lower() in _EXIT_WORDS:
                break
            if not line:
                continue

            turn_task = asyncio.create_task(
                run_turn(line, registry, db, resolver, config, model)
            )
            turn_task.add_done_callback(_print_result)
    finally:
        reader_task.cancel()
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
