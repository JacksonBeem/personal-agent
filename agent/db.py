"""Async SQLite persistence: approvals + an append-only episodic log.

A single module-level connection is opened by :func:`init_db` and reused.
``aiosqlite`` runs the connection on its own thread and serialises access, so
sharing it across asyncio tasks is safe. ``tool_args`` and ``payload`` are
stored as JSON strings.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import aiosqlite

_conn: aiosqlite.Connection | None = None

# Optional live event bus. When set, every logged episode is also published for
# SSE clients (the DB write happens first — it stays the source of truth).
_bus: Any = None


def set_event_bus(bus: Any) -> None:
    """Attach (or clear, with ``None``) the live event bus used by ``log_episode``."""
    global _bus
    _bus = bus


# Episode kinds whose text is worth indexing for cross-session recall. Tool
# noise (raw tool_result payloads, approval bookkeeping) is intentionally left
# out so recall surfaces conversation, not plumbing.
_RECALLABLE_KINDS = {"user_msg", "model_msg"}


def _connection() -> aiosqlite.Connection:
    if _conn is None:
        raise RuntimeError("db not initialised; call init_db(path) first")
    return _conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def init_db(path: str) -> None:
    """Open (or reopen) the database at ``path`` and ensure the schema exists."""
    global _conn
    if _conn is not None:
        await _conn.close()
    _conn = await aiosqlite.connect(path)
    await _conn.execute("PRAGMA journal_mode=WAL;")
    await _conn.execute(
        """
        CREATE TABLE IF NOT EXISTS approvals (
            id          TEXT PRIMARY KEY,
            tool_name   TEXT NOT NULL,
            tool_args   TEXT NOT NULL,
            tier        TEXT NOT NULL,
            status      TEXT NOT NULL,   -- pending | approved | denied
            created_at  TEXT NOT NULL,
            resolved_at TEXT
        )
        """
    )
    await _conn.execute(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            ts      TEXT NOT NULL,
            kind    TEXT NOT NULL,       -- user_msg | model_msg | tool_call |
                                         -- tool_result | approval_request |
                                         -- approval_resolved | memory_recall |
                                         -- context_file | turn_metrics
            payload TEXT NOT NULL        -- JSON
        )
        """
    )
    # Full-text index over recallable episode text (Hermes-style cross-session
    # recall). Metadata columns are UNINDEXED so only `text` is searched.
    await _conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
            text,
            kind UNINDEXED,
            ts UNINDEXED,
            episode_id UNINDEXED
        )
        """
    )
    # Persistent "approve always" allowlist for the permission gate.
    await _conn.execute(
        """
        CREATE TABLE IF NOT EXISTS auto_approvals (
            tool_name  TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        )
        """
    )
    await _conn.commit()


async def close_db() -> None:
    """Close the connection if open (clean shutdown / test cleanup)."""
    global _conn
    if _conn is not None:
        await _conn.close()
        _conn = None


async def create_approval(record: dict[str, Any]) -> str:
    """Insert a `pending` approval row and return its id.

    ``record`` must carry ``tool_name``, ``tool_args`` (a dict) and ``tier``.
    """
    conn = _connection()
    approval_id = record.get("id") or uuid.uuid4().hex
    await conn.execute(
        "INSERT INTO approvals "
        "(id, tool_name, tool_args, tier, status, created_at, resolved_at) "
        "VALUES (?, ?, ?, ?, 'pending', ?, NULL)",
        (
            approval_id,
            record["tool_name"],
            json.dumps(record["tool_args"]),
            record["tier"],
            _now(),
        ),
    )
    await conn.commit()
    return approval_id


async def set_approval_status(approval_id: str, status: str) -> None:
    """Update an approval's status to ``approved`` or ``denied`` and stamp it."""
    conn = _connection()
    await conn.execute(
        "UPDATE approvals SET status = ?, resolved_at = ? WHERE id = ?",
        (status, _now(), approval_id),
    )
    await conn.commit()


def _approval_row(row: tuple[Any, ...]) -> dict[str, Any]:
    keys = (
        "id",
        "tool_name",
        "tool_args",
        "tier",
        "status",
        "created_at",
        "resolved_at",
    )
    record = dict(zip(keys, row))
    record["tool_args"] = json.loads(record["tool_args"])
    return record


async def get_approval(approval_id: str) -> dict[str, Any] | None:
    conn = _connection()
    cursor = await conn.execute(
        "SELECT id, tool_name, tool_args, tier, status, created_at, resolved_at "
        "FROM approvals WHERE id = ?",
        (approval_id,),
    )
    row = await cursor.fetchone()
    return _approval_row(row) if row is not None else None


async def get_all_approvals() -> list[dict[str, Any]]:
    """All approval rows, oldest first (used by tests and inspection)."""
    conn = _connection()
    cursor = await conn.execute(
        "SELECT id, tool_name, tool_args, tier, status, created_at, resolved_at "
        "FROM approvals ORDER BY created_at"
    )
    rows = await cursor.fetchall()
    return [_approval_row(row) for row in rows]


async def log_episode(kind: str, payload: dict[str, Any]) -> None:
    """Append one event to the episodic log (and index it for recall if useful)."""
    conn = _connection()
    ts = _now()
    cursor = await conn.execute(
        "INSERT INTO episodes (ts, kind, payload) VALUES (?, ?, ?)",
        (ts, kind, json.dumps(payload, default=str)),
    )
    episode_id = cursor.lastrowid
    text = payload.get("text") if kind in _RECALLABLE_KINDS else None
    if isinstance(text, str) and text.strip():
        await conn.execute(
            "INSERT INTO memory_fts (text, kind, ts, episode_id) VALUES (?, ?, ?, ?)",
            (text, kind, ts, episode_id),
        )
    await conn.commit()
    # Live push AFTER the durable write, so the bus never gets ahead of the DB.
    if _bus is not None:
        await _bus.publish(
            {"id": episode_id, "ts": ts, "kind": kind, "payload": payload}
        )


def _fts_match_expr(query: str) -> str | None:
    """Build a safe FTS5 MATCH expression: OR of quoted word tokens.

    Raw user text can contain FTS5 operators (quotes, parentheses, ``*``) that
    would raise a syntax error, so we extract word tokens and quote each.
    """
    tokens = re.findall(r"\w+", query)
    if not tokens:
        return None
    return " OR ".join(f'"{token}"' for token in tokens)


async def recall(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Return up to ``limit`` past episodes most relevant to ``query``.

    Ranked by FTS5 bm25 (best match first). Returns ``[]`` when the query has no
    usable terms or nothing matches.
    """
    match_expr = _fts_match_expr(query)
    if match_expr is None:
        return []
    conn = _connection()
    cursor = await conn.execute(
        "SELECT text, kind, ts, episode_id FROM memory_fts "
        "WHERE memory_fts MATCH ? ORDER BY rank LIMIT ?",
        (match_expr, limit),
    )
    rows = await cursor.fetchall()
    return [
        {"text": r[0], "kind": r[1], "ts": r[2], "episode_id": r[3]} for r in rows
    ]


async def add_auto_approval(tool_name: str) -> None:
    """Persistently allowlist ``tool_name`` (idempotent)."""
    conn = _connection()
    await conn.execute(
        "INSERT OR IGNORE INTO auto_approvals (tool_name, created_at) VALUES (?, ?)",
        (tool_name, _now()),
    )
    await conn.commit()


async def is_auto_approved(tool_name: str) -> bool:
    conn = _connection()
    cursor = await conn.execute(
        "SELECT 1 FROM auto_approvals WHERE tool_name = ?", (tool_name,)
    )
    return await cursor.fetchone() is not None


async def get_auto_approvals() -> list[str]:
    conn = _connection()
    cursor = await conn.execute(
        "SELECT tool_name FROM auto_approvals ORDER BY created_at"
    )
    return [row[0] for row in await cursor.fetchall()]


async def get_episodes(kind: str | None = None) -> list[dict[str, Any]]:
    """Episodes in order, optionally filtered by ``kind``. ``payload`` is parsed."""
    conn = _connection()
    if kind is None:
        cursor = await conn.execute(
            "SELECT id, ts, kind, payload FROM episodes ORDER BY id"
        )
    else:
        cursor = await conn.execute(
            "SELECT id, ts, kind, payload FROM episodes WHERE kind = ? ORDER BY id",
            (kind,),
        )
    rows = await cursor.fetchall()
    return [
        {"id": r[0], "ts": r[1], "kind": r[2], "payload": json.loads(r[3])}
        for r in rows
    ]


async def get_recent_episodes(limit: int = 50) -> list[dict[str, Any]]:
    """The most recent ``limit`` episodes, returned oldest-first (for backfill)."""
    conn = _connection()
    cursor = await conn.execute(
        "SELECT id, ts, kind, payload FROM episodes ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = await cursor.fetchall()
    rows = list(reversed(rows))
    return [
        {"id": r[0], "ts": r[1], "kind": r[2], "payload": json.loads(r[3])}
        for r in rows
    ]


async def get_context_files(limit: int = 50) -> list[dict[str, Any]]:
    """Distinct files most recently pulled into context, newest first.

    Sourced from ``context_file`` episodes (logged by the loop when a
    context-source tool reads a file). Deduplicated by path, keeping the most
    recent read of each.
    """
    conn = _connection()
    cursor = await conn.execute(
        "SELECT ts, payload FROM episodes WHERE kind = 'context_file' "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = await cursor.fetchall()
    seen: set[str] = set()
    files: list[dict[str, Any]] = []
    for ts, payload in rows:
        data = json.loads(payload)
        path = data.get("path")
        if not path or path in seen:
            continue
        seen.add(path)
        files.append({"path": path, "tool": data.get("tool"), "ts": ts})
    return files


async def get_metrics_summary() -> dict[str, Any]:
    """Aggregate ``turn_metrics`` episodes into cumulative totals + the last turn.

    Returns zeroed totals when no turns have run yet, so the panel can render
    before the first turn.
    """
    episodes = await get_episodes("turn_metrics")
    totals = {
        "turns": 0,
        "tool_calls": 0,
        "approved": 0,
        "denied": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    latencies: list[int] = []
    for episode in episodes:
        payload = episode["payload"]
        totals["turns"] += 1
        for key in (
            "tool_calls",
            "approved",
            "denied",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ):
            totals[key] += int(payload.get(key) or 0)
        if payload.get("latency_ms") is not None:
            latencies.append(int(payload["latency_ms"]))
    return {
        "totals": totals,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else None,
        "last_turn": episodes[-1]["payload"] if episodes else None,
    }


async def get_latest_recall() -> dict[str, Any] | None:
    """The most recent memory-recall event (query + recalled snippets), or None."""
    conn = _connection()
    cursor = await conn.execute(
        "SELECT ts, payload FROM episodes WHERE kind = 'memory_recall' "
        "ORDER BY id DESC LIMIT 1"
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    ts, payload = row
    data = json.loads(payload)
    return {"ts": ts, "query": data.get("query"), "hits": data.get("hits", [])}


async def get_pending_approvals() -> list[dict[str, Any]]:
    """Approval rows still awaiting a decision, oldest first (for the panel)."""
    conn = _connection()
    cursor = await conn.execute(
        "SELECT id, tool_name, tool_args, tier, status, created_at, resolved_at "
        "FROM approvals WHERE status = 'pending' ORDER BY created_at"
    )
    rows = await cursor.fetchall()
    return [_approval_row(row) for row in rows]
