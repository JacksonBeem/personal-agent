"""Approval resolvers.

A resolver is the out-of-process half of the permission gate. The gate calls
``wait_for(approval_id)`` and suspends; something else calls
``resolve(approval_id, decision)`` to wake it.

The suspend/resume machinery is identical for every resolver and lives in
:class:`BaseResolver`. Subclasses differ ONLY in how they *announce* a pending
approval to a human:

* :class:`TerminalResolver` prints a y/a/n prompt to the terminal.
* :class:`WebResolver` announces nothing here — the web panel already learns of
  the pending approval from the live episode stream (an ``approval_request``
  event) and the ``/api/approvals`` endpoint.

Because ``wait_for``/``resolve`` are shared verbatim, the two are drop-in
interchangeable at the :class:`Resolver` protocol — which the parity test
enforces. This is the payoff of the M1 async-approval contract: swapping the
terminal for the web surface is an injection, not a rewrite.

The decision is a tri-state (:class:`Decision`): approve once, approve always
(persist to the gate's allowlist), or deny.
"""

from __future__ import annotations

import asyncio
import sys
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class Decision(Enum):
    APPROVE_ONCE = "approve_once"
    APPROVE_ALWAYS = "approve_always"
    DENY = "deny"

    @property
    def approved(self) -> bool:
        return self is not Decision.DENY


@runtime_checkable
class Resolver(Protocol):
    async def wait_for(self, approval_id: str) -> Decision:
        """Block the calling task until ``approval_id`` is resolved; return the decision."""
        ...

    async def resolve(self, approval_id: str, decision: Decision) -> None:
        """Record a decision and wake whoever is waiting on ``approval_id``."""
        ...


class BaseResolver:
    """Shared asyncio suspend/resume; subclasses override ``_announce`` only."""

    # Set True by resolvers whose decisions arrive on stdin, so ``main`` knows
    # whether to route a typed line to an approval. Outside the protocol.
    reads_stdin: bool = False

    def __init__(self) -> None:
        # approval_id -> (event, result-holder)
        self._pending: dict[str, tuple[asyncio.Event, dict[str, Decision]]] = {}

    def pending_ids(self) -> list[str]:
        """Approval ids currently awaiting a decision, oldest first."""
        return list(self._pending)

    async def _announce(self, approval_id: str) -> None:
        """Surface the pending approval to a human. Default: do nothing."""

    async def wait_for(self, approval_id: str) -> Decision:
        event = asyncio.Event()
        holder: dict[str, Decision] = {"decision": Decision.DENY}
        self._pending[approval_id] = (event, holder)
        await self._announce(approval_id)
        try:
            await event.wait()
        finally:
            self._pending.pop(approval_id, None)
        return holder["decision"]

    async def resolve(self, approval_id: str, decision: Decision) -> None:
        entry = self._pending.get(approval_id)
        if entry is None:
            return  # unknown or already-resolved id; ignore
        event, holder = entry
        holder["decision"] = decision
        event.set()


class TerminalResolver(BaseResolver):
    """Resolver whose decisions arrive as terminal input (y / a / n).

    It does NOT read stdin itself — the single shared input loop in ``agent.main``
    reads a line and calls ``resolve``. That keeps exactly one reader on stdin.
    """

    reads_stdin = True

    def __init__(self, db: Any, *, out: Any = sys.stderr) -> None:
        super().__init__()
        self._db = db
        self._out = out

    async def _announce(self, approval_id: str) -> None:
        record = await self._db.get_approval(approval_id)
        if record is not None:
            print(
                f"\n[approval needed] {record['tool_name']}("
                f"{record['tool_args']}) tier={record['tier']}  ->  "
                f"approve? [y]es once / [a]lways / [N]o",
                file=self._out,
                flush=True,
            )


class WebResolver(BaseResolver):
    """Resolver whose decisions arrive via the web panel (HTTP POST -> resolve).

    Nothing to announce here: the panel learns of the pending approval from the
    live episode stream and ``/api/approvals``. Identical suspend/resume to the
    terminal resolver — that is what the parity test checks.
    """

    reads_stdin = False
