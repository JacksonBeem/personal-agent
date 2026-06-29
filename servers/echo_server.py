"""Milestone 0 MCP server: a single READ_ONLY tool, `text_stats`.

This proves the agent loop + MCP tool path end to end with zero risk: the tool
only reads its input and returns counts, so it should auto-run without ever
touching the permission gate.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("echo")


@mcp.tool(
    # `readOnlyHint` is the standard MCP signal; `meta.tier` is the explicit tier
    # this project keys on. Both say the same thing: this tool is safe to run.
    annotations=ToolAnnotations(readOnlyHint=True),
    meta={"tier": "read_only"},
)
def text_stats(text: str) -> dict:
    """Return character, word, and line counts for the given text."""
    return {
        "chars": len(text),
        "words": len(text.split()),
        "lines": len(text.splitlines()) if text else 0,
    }


if __name__ == "__main__":
    mcp.run()
