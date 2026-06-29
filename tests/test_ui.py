"""Tests for the refined web UI: shared turn session, web chat, metrics, context.

These exercise the new pieces added for full in-browser chat plus the insight
views (token/latency/tool metrics and files-in-context), reusing the same
fake-model / real-everything-else style as the milestone tests.

Run: ``./.venv/Scripts/python.exe -m pytest``
"""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

import agent.db as db
from agent.config import load_config
from agent.events import EventBus
from agent.loop import run_turn
from agent.mcp_client import connect_servers
from agent.model import ModelTurn, ToolCall
from agent.resolver import Decision, WebResolver
from agent.session import AgentSession
from agent.tiers import Tier
from agent.web import create_app

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "config.toml")


class FakeModel:
    """Returns pre-scripted model turns in order, ignoring the prompt."""

    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.seen_messages: list[list[dict]] = []

    async def complete(self, messages, tools) -> ModelTurn:
        self.seen_messages.append(messages)
        return self._turns.pop(0)


class FakeRegistry:
    """A registry with no tools (enough for text-only turns)."""

    tools: dict = {}

    def openai_tools(self):
        return []

    def tier_of(self, name):
        return Tier.SIDE_EFFECT

    def context_kind_of(self, name):
        return None


@pytest_asyncio.fixture
async def fresh_db(tmp_path):
    await db.init_db(str(tmp_path / "agent.db"))
    try:
        yield db
    finally:
        db.set_event_bus(None)
        await db.close_db()


async def _wait_for_metrics(turns: int = 1, tries: int = 600) -> bool:
    """Poll until ``turns`` turn_metrics episodes exist (a turn logs one at its end)."""
    import asyncio

    for _ in range(tries):
        if len(await db.get_episodes("turn_metrics")) >= turns:
            return True
        await asyncio.sleep(0.005)
    return False


# --------------------------------------------------------------------------- #
# Session serializes turns and records per-turn metrics (incl. token usage)
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_session_runs_turn_and_records_metrics(fresh_db):
    config = load_config(_CONFIG_PATH)
    bus = EventBus()
    db.set_event_bus(bus)
    model = FakeModel(
        [
            ModelTurn(
                text="hello there",
                tool_calls=[],
                usage={"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            )
        ]
    )
    session = AgentSession(FakeRegistry(), db, WebResolver(), config, model, bus)
    session.start()
    await session.submit("hi", "web")
    assert await _wait_for_metrics(1)
    await session.aclose()

    summary = await db.get_metrics_summary()
    assert summary["totals"]["turns"] == 1
    assert summary["totals"]["total_tokens"] == 17
    assert summary["last_turn"]["source"] == "web"
    assert summary["last_turn"]["latency_ms"] >= 0

    # user_msg carries its origin so the unified transcript can label it.
    users = await db.get_episodes("user_msg")
    assert users[0]["payload"]["source"] == "web"


# --------------------------------------------------------------------------- #
# Web chat endpoint: POST starts a turn through the shared session
# --------------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def chat_client(fresh_db):
    config = load_config(_CONFIG_PATH)
    bus = EventBus()
    db.set_event_bus(bus)
    resolver = WebResolver()
    model = FakeModel([ModelTurn(text="answer", tool_calls=[])])
    session = AgentSession(FakeRegistry(), db, resolver, config, model, bus)
    session.start()
    app = create_app(db, resolver, None, config, bus, session)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel") as c:
        yield SimpleNamespace(c=c, session=session, config=config)
    await session.aclose()


@pytest.mark.asyncio
async def test_web_chat_starts_a_turn(chat_client):
    resp = await chat_client.c.post("/api/chat", json={"text": "hello"})
    assert resp.status_code == 200 and resp.json()["ok"] is True

    assert await _wait_for_metrics(1)
    models = await db.get_episodes("model_msg")
    assert any(e["payload"].get("text") == "answer" for e in models)
    users = await db.get_episodes("user_msg")
    assert users[0]["payload"]["source"] == "web"


@pytest.mark.asyncio
async def test_chat_rejects_empty_and_reports_metrics(chat_client):
    bad = await chat_client.c.post("/api/chat", json={"text": "   "})
    assert bad.status_code == 400

    await chat_client.c.post("/api/chat", json={"text": "hello"})
    assert await _wait_for_metrics(1)
    metrics = (await chat_client.c.get("/api/metrics")).json()
    assert metrics["totals"]["turns"] >= 1

    state = (await chat_client.c.get("/api/state")).json()
    assert state["chat_enabled"] is True


@pytest.mark.asyncio
async def test_chat_unavailable_without_session(fresh_db):
    config = load_config(_CONFIG_PATH)
    bus = EventBus()
    app = create_app(db, WebResolver(), None, config, bus, None)  # no session
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel") as c:
        resp = await c.post("/api/chat", json={"text": "hi"})
        assert resp.status_code == 503
        state = (await c.get("/api/state")).json()
        assert state["chat_enabled"] is False


# --------------------------------------------------------------------------- #
# File context: a read-only file read is tracked and surfaced
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_file_read_is_tracked_as_context(fresh_db, tmp_path):
    target = tmp_path / "ctx.txt"
    target.write_text("important background", encoding="utf-8")
    os.environ["AGENT_FS_ROOT"] = str(tmp_path)  # confine fs server to the temp dir
    config = load_config(_CONFIG_PATH)
    registry = await connect_servers(config)
    try:
        # read_file is READ_ONLY -> auto-runs, never prompts.
        assert registry.tier_of("read_file") is Tier.READ_ONLY
        assert registry.context_kind_of("read_file") == "file"

        model = FakeModel(
            [
                ModelTurn(
                    text=None,
                    tool_calls=[ToolCall("c1", "read_file", {"path": "ctx.txt"})],
                ),
                ModelTurn(text="I read the file.", tool_calls=[]),
            ]
        )
        out = await run_turn(
            "read ctx.txt", registry, db, WebResolver(), config, model, "web"
        )
        assert "read the file" in out

        files = await db.get_context_files()
        assert any(f["path"].endswith("ctx.txt") for f in files)
        # read-only auto-runs: no approval row created
        assert await db.get_all_approvals() == []
    finally:
        await registry.aclose()
        os.environ.pop("AGENT_FS_ROOT", None)


# --------------------------------------------------------------------------- #
# fs server confines reads to its root (no traversal escape)
# --------------------------------------------------------------------------- #
def test_fs_server_confines_to_root(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_FS_ROOT", str(tmp_path))
    import importlib

    import servers.fs_server as fs

    fs = importlib.reload(fs)  # pick up the patched root
    inside = tmp_path / "ok.txt"
    inside.write_text("hi", encoding="utf-8")
    assert fs.read_file("ok.txt")["content"] == "hi"
    with pytest.raises(ValueError):
        fs.read_file(os.path.join("..", "..", "etc", "passwd"))


# --------------------------------------------------------------------------- #
# Auth: a configured token gates every surface (and login issues a cookie)
# --------------------------------------------------------------------------- #
_TOKEN = "s3cret-panel-token"


@pytest_asyncio.fixture
async def auth_client(fresh_db):
    config = replace(load_config(_CONFIG_PATH), auth_token=_TOKEN)
    bus = EventBus()
    db.set_event_bus(bus)
    app = create_app(db, WebResolver(), None, config, bus, None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel") as c:
        yield c


@pytest.mark.asyncio
async def test_api_requires_token(auth_client):
    assert (await auth_client.get("/api/state")).status_code == 401
    assert (await auth_client.get("/events")).status_code == 401
    bad = await auth_client.get(
        "/api/state", headers={"Authorization": "Bearer wrong"}
    )
    assert bad.status_code == 401
    ok = await auth_client.get(
        "/api/state", headers={"Authorization": f"Bearer {_TOKEN}"}
    )
    assert ok.status_code == 200


@pytest.mark.asyncio
async def test_page_redirects_and_login_sets_cookie(auth_client):
    # An unauthenticated page bounces to the login form (no redirect-follow).
    page = await auth_client.get("/", follow_redirects=False)
    assert page.status_code == 303 and page.headers["location"] == "/login"
    assert (await auth_client.get("/login")).status_code == 200  # login is public

    # Wrong token -> 401, no cookie.
    bad = await auth_client.post(
        "/login", data={"token": "nope"}, follow_redirects=False
    )
    assert bad.status_code == 401

    # Correct token -> 303 + session cookie; the client now passes /api/state.
    good = await auth_client.post(
        "/login", data={"token": _TOKEN}, follow_redirects=False
    )
    assert good.status_code == 303
    assert "panel_session" in good.headers.get("set-cookie", "")
    assert (await auth_client.get("/api/state")).status_code == 200


@pytest.mark.asyncio
async def test_no_token_means_open_loopback(fresh_db):
    config = load_config(_CONFIG_PATH)  # auth_token defaults to None
    assert config.auth_token is None
    bus = EventBus()
    app = create_app(db, WebResolver(), None, config, bus, None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel") as c:
        assert (await c.get("/api/state")).status_code == 200  # open in dev
