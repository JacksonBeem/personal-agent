"""Milestone 1 MCP server: a single SIDE_EFFECT tool, `append_note`.

This is the tool used to prove the permission gate actually blocks/permits a
side-effecting call. It appends a line to a notes file. The file path can be
overridden with the ``NOTES_FILE`` environment variable so tests can point it at
a throwaway location; otherwise it defaults to ``notes.txt`` at the project root.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("notes")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _notes_path() -> str:
    return os.environ.get("NOTES_FILE") or os.path.join(_PROJECT_ROOT, "notes.txt")


@mcp.tool(
    # Not read-only and not destructive -> a plain side effect that must be gated.
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
    meta={"tier": "side_effect"},
)
def append_note(text: str) -> dict:
    """Append a single line to the local notes file."""
    path = _notes_path()
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text.rstrip("\n") + "\n")
    return {"ok": True, "path": path, "appended": text}


if __name__ == "__main__":
    mcp.run()
