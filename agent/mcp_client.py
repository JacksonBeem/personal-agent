"""MCP client wrapper.

Launches each configured MCP server over stdio, lists its tools, and records
each tool's tier (classified from the tool's own metadata at registration time).

Lifecycle note (important): the MCP SDK's ``stdio_client`` / ``ClientSession``
use anyio cancel scopes that MUST be entered and exited in the *same* asyncio
task. So each server runs inside its own dedicated task that opens the session,
registers its tools, then parks on a shutdown event; ``aclose`` sets that event
and awaits the task. The enter and exit therefore always happen in one task,
regardless of which task calls ``connect_servers`` / ``aclose``. Tool *calls*
issued from other tasks are fine — only context enter/exit is task-bound.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.tiers import Tier, classify_tool

if TYPE_CHECKING:
    from agent.config import Config

# Project root = the directory containing both `agent/` and `servers/`.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PYTHON_NAMES = {"python", "python3", "python.exe", "python3.exe", "py", "py.exe"}


@dataclass
class ToolEntry:
    name: str
    description: str
    schema: dict
    tier: Tier
    session: ClientSession
    # If the tool declares itself a context source (e.g. ``context_source: "file"``
    # in its metadata), the loop records what it pulled into context so the panel
    # can show it. ``None`` for ordinary tools.
    context_kind: str | None = None


class ToolRegistry:
    """Maps tool name -> {schema, tier, session} and owns server task lifetimes."""

    def __init__(self) -> None:
        self.tools: dict[str, ToolEntry] = {}
        # (server task, its shutdown event) for each connected server.
        self._handles: list[tuple[asyncio.Task, asyncio.Event]] = []

    def add(self, entry: ToolEntry) -> None:
        self.tools[entry.name] = entry

    def tier_of(self, name: str) -> Tier:
        entry = self.tools.get(name)
        # Unknown tool -> treat as unsafe (conservative), same as classify_tool.
        return entry.tier if entry is not None else Tier.SIDE_EFFECT

    def context_kind_of(self, name: str) -> str | None:
        """The tool's declared context-source kind (e.g. ``"file"``), or None."""
        entry = self.tools.get(name)
        return entry.context_kind if entry is not None else None

    def openai_tools(self) -> list[dict]:
        """The tool list in OpenAI/Ollama function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": entry.name,
                    "description": entry.description,
                    "parameters": entry.schema or {"type": "object", "properties": {}},
                },
            }
            for entry in self.tools.values()
        ]

    def _register_handle(self, task: asyncio.Task, shutdown: asyncio.Event) -> None:
        self._handles.append((task, shutdown))

    async def aclose(self) -> None:
        """Signal every server task to exit its session and wait for them."""
        for _, shutdown in self._handles:
            shutdown.set()
        tasks = [task for task, _ in self._handles]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._handles.clear()


def _resolve_command(command: str) -> str:
    """Map a bare ``python`` to the current interpreter so the venv is used."""
    if os.path.basename(command).lower() in _PYTHON_NAMES:
        return sys.executable
    return command


async def _run_server(
    params: StdioServerParameters,
    registry: ToolRegistry,
    ready: asyncio.Event,
    shutdown: asyncio.Event,
    errbox: list[BaseException],
) -> None:
    """Own one server's stdio session for its whole lifetime (single task)."""
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                for tool in listed.tools:
                    meta = dict(tool.meta or {})
                    if tool.annotations is not None:
                        # Standard hints feed the classifier as a fallback when
                        # no explicit `tier` is present.
                        for key, value in tool.annotations.model_dump(
                            exclude_none=True
                        ).items():
                            meta.setdefault(key, value)
                    registry.add(
                        ToolEntry(
                            name=tool.name,
                            description=tool.description or "",
                            schema=tool.inputSchema or {},
                            tier=classify_tool(tool.name, meta),
                            session=session,
                            context_kind=meta.get("context_source"),
                        )
                    )
                ready.set()  # tools registered; connect_servers may proceed
                await shutdown.wait()  # park until aclose()
    except Exception as exc:  # surface startup failures to connect_servers
        errbox.append(exc)
    finally:
        ready.set()  # never let connect_servers hang if we failed early


async def connect_servers(config: "Config") -> ToolRegistry:
    """Launch every configured MCP server and build a populated registry."""
    registry = ToolRegistry()
    for server in config.mcp_servers:
        params = StdioServerParameters(
            command=_resolve_command(server.command),
            args=list(server.args),
            cwd=_PROJECT_ROOT,  # so `-m servers.<x>` and notes.txt resolve
            env={**os.environ},  # inherit env (carries NOTES_FILE, PATH, ...)
        )
        ready = asyncio.Event()
        shutdown = asyncio.Event()
        errbox: list[BaseException] = []
        task = asyncio.create_task(
            _run_server(params, registry, ready, shutdown, errbox),
            name=f"mcp-server:{server.name}",
        )
        await ready.wait()
        if errbox:
            # This server failed; tear down any already-running ones, then fail.
            await registry.aclose()
            raise RuntimeError(
                f"MCP server {server.name!r} failed to start"
            ) from errbox[0]
        registry._register_handle(task, shutdown)
    return registry


async def call_tool(registry: ToolRegistry, tool_name: str, args: dict) -> dict:
    """Invoke an MCP tool and normalise its result to a dict.

    Tools that declare structured output return ``structuredContent``; tools
    that return a plain ``dict`` come back as a JSON text block, so we parse it.
    """
    entry = registry.tools[tool_name]
    result = await entry.session.call_tool(tool_name, args)

    if result.structuredContent is not None:
        return result.structuredContent

    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    joined = "\n".join(texts)
    try:
        parsed = json.loads(joined)
    except (ValueError, TypeError):
        return {"text": joined, "is_error": bool(result.isError)}
    return parsed if isinstance(parsed, dict) else {"result": parsed}
