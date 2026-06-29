"""Risk classification for tools.

A tool's tier decides whether a call needs human approval. The tier comes from
the tool's *own* metadata (declared by the server), never from model text or
from the content of any tool result — that separation is what makes the gate
injection-resistant.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid an import cycle; only needed for type hints
    from agent.config import Config


class Tier(Enum):
    READ_ONLY = "read_only"
    SIDE_EFFECT = "side_effect"
    DESTRUCTIVE = "destructive"


def classify_tool(tool_name: str, tool_meta: dict) -> Tier:
    """Classify a tool from its metadata.

    Priority:
      1. an explicit ``tier`` field in the tool's metadata/annotations;
      2. the standard MCP annotation hints (``destructiveHint``/``readOnlyHint``);
      3. a conservative fallback of ``SIDE_EFFECT`` — an *unknown* tool is
         treated as unsafe, never as read-only.
    """
    raw = tool_meta.get("tier")
    if isinstance(raw, str):
        try:
            return Tier(raw.strip().lower())
        except ValueError:
            pass  # unrecognised explicit tier -> fall through to hints

    # Destructive is checked first: if a tool claims to be both, treat it as the
    # more dangerous of the two.
    if tool_meta.get("destructiveHint") is True:
        return Tier.DESTRUCTIVE
    if tool_meta.get("readOnlyHint") is True:
        return Tier.READ_ONLY

    return Tier.SIDE_EFFECT


def tier_requires_approval(tier: Tier, config: "Config") -> bool:
    """True unless this tier is in the configured auto-approve set."""
    return tier.value not in config.auto_approve_tiers
