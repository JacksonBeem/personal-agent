"""The permission gate.

Every side-effecting tool call passes through :func:`authorize`. The gate is
*async and out-of-process by contract*: it never calls ``input()``. Instead it
writes a pending-approval row, then awaits a :class:`~agent.resolver.Resolver`
that blocks only the current task until some other party (a terminal prompt
today, a phone push later) resolves it.

A persistent allowlist ("approve always") lets a previously trusted tool run
without prompting again — but DESTRUCTIVE tools are NEVER allowlisted; they
always prompt, no matter what.

NOTE: the spec lists ``authorize(tool_name, tool_args, tier, db, resolver)``;
``config`` is added because the auto-approve decision is config-driven
(``tier_requires_approval``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent import tiers
from agent.resolver import Decision
from agent.tiers import Tier

if TYPE_CHECKING:
    from agent.config import Config
    from agent.resolver import Resolver


async def authorize(
    tool_name: str,
    tool_args: dict[str, Any],
    tier: "Tier",
    db: Any,
    resolver: "Resolver",
    config: "Config",
) -> bool:
    """Return True if the call may proceed, False if a human denied it.

    Order: auto-approved tiers run immediately; then the persistent allowlist
    (non-destructive only); otherwise a `pending` row is written and we suspend
    on the resolver until it is resolved out-of-band.
    """
    if not tiers.tier_requires_approval(tier, config):
        await db.log_episode(
            "tool_call",
            {"tool": tool_name, "tier": tier.value, "auto_authorized": True},
        )
        return True

    # Persistent allowlist — but destructive actions always re-prompt.
    if tier is not Tier.DESTRUCTIVE and await db.is_auto_approved(tool_name):
        await db.log_episode(
            "tool_call",
            {"tool": tool_name, "tier": tier.value, "auto_authorized": "allowlist"},
        )
        return True

    approval_id = await db.create_approval(
        {"tool_name": tool_name, "tool_args": tool_args, "tier": tier.value}
    )
    await db.log_episode(
        "approval_request",
        {
            "approval_id": approval_id,
            "tool": tool_name,
            "tool_args": tool_args,
            "tier": tier.value,
        },
    )

    # Suspends THIS task only (asyncio), never the event loop.
    decision = await resolver.wait_for(approval_id)

    # "approve always" persists to the allowlist — except for destructive tools,
    # which we refuse to make permanent (defence in depth).
    if decision is Decision.APPROVE_ALWAYS and tier is not Tier.DESTRUCTIVE:
        await db.add_auto_approval(tool_name)

    approved = decision.approved
    await db.set_approval_status(approval_id, "approved" if approved else "denied")
    await db.log_episode(
        "approval_resolved",
        {"approval_id": approval_id, "approved": approved, "decision": decision.value},
    )
    return approved
