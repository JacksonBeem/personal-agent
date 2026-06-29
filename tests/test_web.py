"""M1.5 tests: resolver parity, event bus, panel endpoints, safety, lifecycle.

The headline is ``test_resolver_parity`` — it drives the SAME gate flow through
both the terminal and web resolvers and asserts identical behavior, enforcing
that they stay drop-in interchangeable at the ``Resolver`` protocol.
"""

from __future__ import annotations

import asyncio
import io
import os
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

import agent.db as db
from agent import gate
from agent.config import load_config
from agent.events import EventBus
from agent.resolver import Decision, Resolver, TerminalResolver, WebResolver
from agent.server import WebServer
from agent.tiers import Tier
from agent.web import create_app

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "config.toml")


def _config():
    return load_config(_CONFIG_PATH)


@pytest_asyncio.fixture
async def fresh_db(tmp_path):
    await db.init_db(str(tmp_path / "agent.db"))
    try:
        yield db
    finally:
        db.set_event_bus(None)
        await db.close_db()


async def _wait_pending(resolver) -> str:
    for _ in range(400):
        ids = resolver.pending_ids()
        if ids:
            return ids[0]
        await asyncio.sleep(0.005)
    raise AssertionError("no pending approval appeared")


# --------------------------------------------------------------------------- #
# Parity: terminal and web resolvers are interchangeable through the gate
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_resolver",
    [lambda: TerminalResolver(db, out=io.StringIO()), lambda: WebResolver()],
    ids=["terminal", "web"],
)
@pytest.mark.parametrize(
    "decision, expect_approved, expect_status",
    [
        (Decision.APPROVE_ONCE, True, "approved"),
        (Decision.APPROVE_ALWAYS, True, "approved"),
        (Decision.DENY, False, "denied"),
    ],
)
async def test_resolver_parity(
    fresh_db, make_resolver, decision, expect_approved, expect_status
):
    resolver = make_resolver()
    assert isinstance(resolver, Resolver)  # both satisfy the protocol

    config = _config()
    task = asyncio.create_task(
        gate.authorize("append_note", {"text": "x"}, Tier.SIDE_EFFECT, db, resolver, config)
    )
    approval_id = await _wait_pending(resolver)
    await resolver.resolve(approval_id, decision)

    approved = await asyncio.wait_for(task, timeout=2)
    assert approved is expect_approved
    record = await db.get_approval(approval_id)
    assert record["status"] == expect_status


# --------------------------------------------------------------------------- #
# EventBus: a logged episode is pushed to subscribers (no polling)
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_logged_episode_is_published(fresh_db):
    bus = EventBus()
    db.set_event_bus(bus)
    async with bus.subscribe() as queue:
        await db.log_episode("user_msg", {"text": "hello bus"})
        event = await asyncio.wait_for(queue.get(), timeout=1)
    assert event["kind"] == "user_msg"
    assert event["payload"]["text"] == "hello bus"


@pytest.mark.asyncio
async def test_eventbus_fans_out_to_all_subscribers(fresh_db):
    bus = EventBus()
    async with bus.subscribe() as q1, bus.subscribe() as q2:
        await bus.publish({"kind": "x", "payload": {}})
        assert (await asyncio.wait_for(q1.get(), 1))["kind"] == "x"
        assert (await asyncio.wait_for(q2.get(), 1))["kind"] == "x"
    assert bus.subscriber_count == 0  # auto-unsubscribed on exit


# --------------------------------------------------------------------------- #
# Panel endpoints (in-process via ASGI transport)
# --------------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def client(fresh_db):
    config = _config()
    bus = EventBus()
    db.set_event_bus(bus)
    resolver = WebResolver()
    app = create_app(db, resolver, None, config, bus)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel") as c:
        yield SimpleNamespace(c=c, resolver=resolver, config=config)


@pytest.mark.asyncio
async def test_state_and_routing_is_a_stub(client):
    body = (await client.c.get("/api/state")).json()
    assert body["current_model"] == client.config.model_chain[0].name
    assert body["routing"]["available"] is False  # M2 not built

    routing = (await client.c.get("/api/routing")).json()
    assert routing["available"] is False
    assert routing["current_model"] == client.config.model_chain[0].name


@pytest.mark.asyncio
async def test_episodes_backfill_endpoint(client):
    await db.log_episode("user_msg", {"text": "alpha-marker"})
    eps = (await client.c.get("/api/episodes?limit=10")).json()
    assert any(e["payload"].get("text") == "alpha-marker" for e in eps)


@pytest.mark.asyncio
async def test_post_resolves_pending_approval_and_persists(client):
    config = client.config
    task = asyncio.create_task(
        gate.authorize(
            "append_note", {"text": "x"}, Tier.SIDE_EFFECT, db, client.resolver, config
        )
    )
    approval_id = await _wait_pending(client.resolver)

    listed = (await client.c.get("/api/approvals")).json()
    assert any(a["id"] == approval_id for a in listed)

    resp = await client.c.post(
        f"/api/approvals/{approval_id}", json={"decision": "approve_always"}
    )
    assert resp.status_code == 200 and resp.json()["ok"] is True

    assert await asyncio.wait_for(task, timeout=2) is True
    assert await db.is_auto_approved("append_note")  # "always" hit the allowlist


@pytest.mark.asyncio
async def test_post_rejects_bad_input(client):
    bad = await client.c.post("/api/approvals/none", json={"decision": "bogus"})
    assert bad.status_code == 400
    unknown = await client.c.post("/api/approvals/none", json={"decision": "deny"})
    assert unknown.status_code == 409  # not pending


# --------------------------------------------------------------------------- #
# Safety: the panel binds to loopback only
# --------------------------------------------------------------------------- #
def test_web_server_refuses_non_loopback():
    app = create_app(db, WebResolver(), None, _config(), EventBus())
    with pytest.raises(ValueError, match="loopback"):
        WebServer(app, host="0.0.0.0")
    WebServer(app, host="127.0.0.1")  # loopback is fine (not started)


# --------------------------------------------------------------------------- #
# Lifecycle: uvicorn-as-task starts on real TCP and shuts down cleanly
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_uvicorn_lifecycle_real_tcp(fresh_db):
    config = _config()
    bus = EventBus()
    db.set_event_bus(bus)
    app = create_app(db, WebResolver(), None, config, bus)
    server = WebServer(app, host="127.0.0.1", port=0)  # ephemeral port
    port = await server.start()
    try:
        async with httpx.AsyncClient() as c:
            resp = await c.get(f"http://127.0.0.1:{port}/api/routing")
            assert resp.status_code == 200
            assert resp.json()["available"] is False
    finally:
        await server.stop()
    assert server._task.done()  # clean shutdown, no orphaned task
