"""Read-only filesystem context server: `read_file` (+ `list_dir`).

This is the capability behind the panel's "files in context" view. ``read_file``
declares ``context_source: "file"`` so the loop records each file it pulls in.

Safety posture (this is a tool an LLM can call, so it must be conservative):

* Both tools are READ_ONLY — they never mutate, so they auto-run without a
  permission prompt, but they also cannot delete or overwrite anything.
* Access is confined to a single root. By default that root is the project
  directory; override it with the ``AGENT_FS_ROOT`` environment variable. Any
  path that resolves outside the root (including via ``..`` traversal or a
  symlink) is refused.
* ``read_file`` is size-capped so a huge file can't blow up a turn's context.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("fs")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The sandbox root: everything readable must live under here.
_ROOT = os.path.realpath(os.environ.get("AGENT_FS_ROOT") or _PROJECT_ROOT)
_MAX_BYTES = 64 * 1024  # cap a single read so context stays bounded


def _confine(path: str) -> str:
    """Resolve ``path`` (relative to the root) and refuse anything outside it."""
    candidate = path if os.path.isabs(path) else os.path.join(_ROOT, path)
    resolved = os.path.realpath(candidate)
    root = os.path.normcase(_ROOT)
    here = os.path.normcase(resolved)
    if here != root and not here.startswith(root + os.sep):
        raise ValueError(f"path escapes the allowed root: {path!r}")
    return resolved


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
    meta={"tier": "read_only", "context_source": "file"},
)
def read_file(path: str) -> dict:
    """Read a UTF-8 text file (within the allowed root) for use as context.

    ``path`` may be absolute or relative to the configured root. Returns the
    resolved path, the (possibly truncated) content, and whether it was cut off.
    """
    resolved = _confine(path)
    with open(resolved, "r", encoding="utf-8", errors="replace") as handle:
        data = handle.read(_MAX_BYTES + 1)
    truncated = len(data) > _MAX_BYTES
    content = data[:_MAX_BYTES]
    return {
        "path": resolved,
        "content": content,
        "truncated": truncated,
        "bytes": len(content.encode("utf-8")),
    }


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
    meta={"tier": "read_only"},
)
def list_dir(path: str = ".") -> dict:
    """List entries of a directory (within the allowed root)."""
    resolved = _confine(path)
    entries = []
    for name in sorted(os.listdir(resolved)):
        full = os.path.join(resolved, name)
        entries.append({"name": name, "is_dir": os.path.isdir(full)})
    return {"path": resolved, "entries": entries}


if __name__ == "__main__":
    mcp.run()
