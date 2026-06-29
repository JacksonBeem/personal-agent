"""The control panel (Starlette app): live feed + approvals + current model.

Design choices baked in here:

* The app is built around the SAME ``Resolver`` the gate uses. A POST to
  ``/api/approvals/{id}`` just calls ``resolver.resolve`` — the gate's suspended
  ``wait_for`` wakes up. No special path; the web panel IS the resolver surface.
* Live updates come from the in-memory :class:`~agent.events.EventBus` over SSE.
  The DB is the source of truth and the backfill source on connect; the bus is
  push-only. No polling.
* The UI is a single self-contained HTML page (vanilla JS + EventSource). No
  React, no build tooling — a single-user feed-plus-buttons panel does not
  warrant it.
* Routing/cost views are a forward-compatible STUB. The model router is M2 and
  does not exist yet, so ``/api/routing`` reports ``available: false`` rather
  than pretending to show a routing decision that nothing produces.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from sse_starlette.sse import EventSourceResponse

from agent.resolver import Decision

if TYPE_CHECKING:
    from agent.config import Config
    from agent.events import EventBus
    from agent.mcp_client import ToolRegistry
    from agent.resolver import Resolver

_DECISIONS = {d.value: d for d in Decision}


def _routing_stub(config: "Config") -> dict[str, Any]:
    """Forward-compatible placeholder until the M2 router exists."""
    chain = [spec.name for spec in config.model_chain]
    return {
        "available": False,
        "reason": "model router (M2) not built; routing & cost views land with it",
        "current_model": chain[0],
        "configured_chain": chain,
    }


def create_app(
    db: Any,
    resolver: "Resolver",
    registry: "ToolRegistry | None",
    config: "Config",
    bus: "EventBus",
) -> Starlette:
    """Build the Starlette panel app bound to this agent's live objects."""

    async def snapshot() -> dict[str, Any]:
        tools = (
            [{"name": n, "tier": e.tier.value} for n, e in registry.tools.items()]
            if registry is not None
            else []
        )
        return {
            "current_model": config.model_chain[0].name,
            "model_chain": [s.name for s in config.model_chain],
            "tools": tools,
            "routing": _routing_stub(config),
            "pending_approvals": await db.get_pending_approvals(),
            "recent_episodes": await db.get_recent_episodes(50),
        }

    async def index(request: Request) -> HTMLResponse:
        return HTMLResponse(_PANEL_HTML)

    async def api_state(request: Request) -> JSONResponse:
        return JSONResponse(await snapshot())

    async def api_episodes(request: Request) -> JSONResponse:
        try:
            limit = int(request.query_params.get("limit", "50"))
        except ValueError:
            limit = 50
        return JSONResponse(await db.get_recent_episodes(max(1, min(limit, 500))))

    async def api_approvals(request: Request) -> JSONResponse:
        return JSONResponse(await db.get_pending_approvals())

    async def api_routing(request: Request) -> JSONResponse:
        return JSONResponse(_routing_stub(config))

    async def api_resolve(request: Request) -> JSONResponse:
        approval_id = request.path_params["approval_id"]
        try:
            body = await request.json()
        except Exception:
            body = {}
        decision = _DECISIONS.get((body or {}).get("decision", ""))
        if decision is None:
            return JSONResponse(
                {"error": "decision must be one of " + ", ".join(_DECISIONS)},
                status_code=400,
            )
        if approval_id not in resolver.pending_ids():
            # Already resolved, expired, or never existed.
            return JSONResponse(
                {"error": "approval not pending"}, status_code=409
            )
        await resolver.resolve(approval_id, decision)
        return JSONResponse(
            {"ok": True, "approval_id": approval_id, "decision": decision.value}
        )

    async def sse_events(request: Request) -> EventSourceResponse:
        async def stream():
            # Backfill from the source of truth, then attach for live push.
            for episode in await db.get_recent_episodes(50):
                yield {"event": "episode", "data": json.dumps(episode, default=str)}
            async with bus.subscribe() as queue:
                yield {"event": "ready", "data": "{}"}
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield {"event": "ping", "data": "{}"}  # keepalive
                        continue
                    yield {"event": "episode", "data": json.dumps(event, default=str)}

        return EventSourceResponse(stream())

    routes = [
        Route("/", index),
        Route("/api/state", api_state),
        Route("/api/episodes", api_episodes),
        Route("/api/approvals", api_approvals),
        Route("/api/approvals/{approval_id}", api_resolve, methods=["POST"]),
        Route("/api/routing", api_routing),
        Route("/events", sse_events),
    ]
    return Starlette(routes=routes)


_PANEL_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Personal Agent — Panel</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #0d1117; color: #c9d1d9; }
  header { padding: 12px 16px; border-bottom: 1px solid #21262d; display: flex;
           gap: 16px; align-items: baseline; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; color: #e6edf3; }
  .pill { padding: 2px 8px; border-radius: 10px; background: #161b22;
          border: 1px solid #30363d; font-size: 12px; }
  .stub { opacity: 0.55; }
  main { display: grid; grid-template-columns: 360px 1fr; gap: 0; height: calc(100vh - 50px); }
  section { padding: 12px 16px; overflow-y: auto; }
  #approvals { border-right: 1px solid #21262d; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
       color: #8b949e; margin: 0 0 10px; }
  .approval { border: 1px solid #30363d; border-radius: 8px; padding: 10px;
              margin-bottom: 10px; background: #161b22; }
  .approval .tool { color: #e6edf3; font-weight: 600; }
  .approval .args { color: #8b949e; font-size: 12px; word-break: break-all; margin: 4px 0 8px; }
  .tier { font-size: 11px; padding: 1px 6px; border-radius: 8px; border: 1px solid #30363d; }
  .tier.side_effect { color: #d29922; } .tier.destructive { color: #f85149; }
  .tier.read_only { color: #3fb950; }
  .btns { display: flex; gap: 6px; margin-top: 8px; }
  button { font: inherit; cursor: pointer; border-radius: 6px; padding: 5px 9px;
           border: 1px solid #30363d; background: #21262d; color: #c9d1d9; }
  button.once { border-color: #2ea043; } button.always { border-color: #1f6feb; }
  button.deny { border-color: #da3633; }
  button:disabled { opacity: .5; cursor: default; }
  .empty { color: #6e7681; font-style: italic; }
  .ev { padding: 4px 0; border-bottom: 1px solid #161b22; white-space: pre-wrap; word-break: break-word; }
  .ev .k { display: inline-block; min-width: 130px; color: #58a6ff; }
  .ev .k.approval_request { color: #d29922; } .ev .k.approval_resolved { color: #3fb950; }
  .ev .k.tool_call { color: #a371f7; } .ev .k.user_msg { color: #e6edf3; }
  #feed { display: flex; flex-direction: column; }
</style>
</head>
<body>
<header>
  <h1>Personal Agent</h1>
  <span class="pill">model: <b id="model">…</b></span>
  <span class="pill stub" id="routing" title="Available once the M2 router exists">routing: M2 (stub)</span>
  <span class="pill" id="conn">connecting…</span>
</header>
<main>
  <section id="approvals">
    <h2>Approvals</h2>
    <div id="approvals-list"><div class="empty">none pending</div></div>
  </section>
  <section id="feed-wrap">
    <h2>Live feed</h2>
    <div id="feed"></div>
  </section>
</main>
<script>
const feed = document.getElementById('feed');
const conn = document.getElementById('conn');

function esc(s){ return (s==null?'':String(s)).replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

function addEvent(ep){
  const div = document.createElement('div');
  div.className = 'ev';
  let summary = ep.payload && (ep.payload.text || ep.payload.tool || JSON.stringify(ep.payload));
  if (summary && summary.length > 240) summary = summary.slice(0,240) + '…';
  div.innerHTML = '<span class="k '+esc(ep.kind)+'">'+esc(ep.kind)+'</span>'+esc(summary);
  feed.appendChild(div);
  feed.parentElement.scrollTop = feed.parentElement.scrollHeight;
}

async function refreshApprovals(){
  const list = document.getElementById('approvals-list');
  const items = await (await fetch('/api/approvals')).json();
  if (!items.length){ list.innerHTML = '<div class="empty">none pending</div>'; return; }
  list.innerHTML = '';
  for (const a of items){
    const el = document.createElement('div');
    el.className = 'approval';
    el.innerHTML =
      '<div class="tool">'+esc(a.tool_name)+' <span class="tier '+esc(a.tier)+'">'+esc(a.tier)+'</span></div>'+
      '<div class="args">'+esc(JSON.stringify(a.tool_args))+'</div>'+
      '<div class="btns">'+
        '<button class="once">Approve once</button>'+
        '<button class="always">Approve always</button>'+
        '<button class="deny">Deny</button>'+
      '</div>';
    const [once, always, deny] = el.querySelectorAll('button');
    once.onclick   = () => decide(a.id, 'approve_once', el);
    always.onclick = () => decide(a.id, 'approve_always', el);
    deny.onclick   = () => decide(a.id, 'deny', el);
    list.appendChild(el);
  }
}

async function decide(id, decision, el){
  el.querySelectorAll('button').forEach(b => b.disabled = true);
  await fetch('/api/approvals/'+id, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({decision})
  });
  // The approval_resolved event will trigger a refresh; refresh now too.
  refreshApprovals();
}

async function init(){
  const s = await (await fetch('/api/state')).json();
  document.getElementById('model').textContent = s.current_model;
  (s.recent_episodes || []).forEach(addEvent);
  refreshApprovals();

  const es = new EventSource('/events');
  es.addEventListener('ready', () => { conn.textContent = 'live'; });
  es.addEventListener('episode', (e) => {
    const ep = JSON.parse(e.data);
    addEvent(ep);
    if (ep.kind === 'approval_request' || ep.kind === 'approval_resolved') refreshApprovals();
  });
  es.onerror = () => { conn.textContent = 'reconnecting…'; };
}
init();
</script>
</body>
</html>
"""
