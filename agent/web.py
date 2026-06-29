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
import hashlib
import hmac
import json
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Route
from sse_starlette.sse import EventSourceResponse

from agent.resolver import Decision

if TYPE_CHECKING:
    from agent.config import Config
    from agent.events import EventBus
    from agent.mcp_client import ToolRegistry
    from agent.resolver import Resolver

_DECISIONS = {d.value: d for d in Decision}

_COOKIE_NAME = "panel_session"
# Routes reachable without authentication (the login surface itself).
_PUBLIC_PATHS = {"/login"}


def _session_value(token: str) -> str:
    """The opaque cookie value proving token knowledge (never the raw token)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _header(scope: dict, name: str) -> str:
    target = name.lower().encode()
    for key, value in scope.get("headers", []):
        if key.lower() == target:
            return value.decode("latin-1")
    return ""


def _cookie(cookie_header: str, name: str) -> str | None:
    if not cookie_header:
        return None
    jar: SimpleCookie = SimpleCookie()
    try:
        jar.load(cookie_header)
    except Exception:
        return None
    morsel = jar.get(name)
    return morsel.value if morsel is not None else None


class TokenAuthMiddleware:
    """Pure-ASGI shared-token gate.

    Authenticates via ``Authorization: Bearer <token>`` (programmatic clients)
    or a ``panel_session`` cookie set at login (browsers — EventSource can't
    send custom headers, so the SSE stream relies on the cookie). Comparisons
    are constant-time. Authed requests pass straight through, so SSE streaming
    is untouched. ``/login`` is always reachable.
    """

    def __init__(self, app, token: str) -> None:
        self.app = app
        self._token = token
        self._session = _session_value(token)

    def _authed(self, scope: dict) -> bool:
        auth = _header(scope, "authorization")
        if auth.startswith("Bearer "):
            if hmac.compare_digest(auth[7:].strip(), self._token):
                return True
        cookie = _cookie(_header(scope, "cookie"), _COOKIE_NAME)
        if cookie is not None and hmac.compare_digest(cookie, self._session):
            return True
        return False

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path in _PUBLIC_PATHS or self._authed(scope):
            return await self.app(scope, receive, send)
        # Unauthenticated: APIs/stream get 401; pages bounce to the login form.
        if path.startswith("/api/") or path == "/events":
            response: Response = JSONResponse(
                {"error": "unauthorized"}, status_code=401
            )
        else:
            response = RedirectResponse("/login", status_code=303)
        await response(scope, receive, send)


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
    session: Any = None,
) -> Starlette:
    """Build the Starlette panel app bound to this agent's live objects.

    ``session`` is the shared :class:`~agent.session.AgentSession`; when present,
    ``POST /api/chat`` submits a turn from the web. When ``None`` (e.g. in unit
    tests of the read-only endpoints) the chat endpoint reports unavailable.
    """

    def _tools() -> list[dict[str, Any]]:
        if registry is None:
            return []
        return [
            {
                "name": n,
                "tier": e.tier.value,
                "context_kind": e.context_kind,
                "description": e.description,
            }
            for n, e in registry.tools.items()
        ]

    async def snapshot() -> dict[str, Any]:
        return {
            "current_model": config.model_chain[0].name,
            "model_chain": [s.name for s in config.model_chain],
            "tools": _tools(),
            "routing": _routing_stub(config),
            "metrics": await db.get_metrics_summary(),
            "context_files": await db.get_context_files(),
            "recall": await db.get_latest_recall(),
            "chat_enabled": session is not None,
            "pending_approvals": await db.get_pending_approvals(),
            "recent_episodes": await db.get_recent_episodes(50),
        }

    async def index(request: Request) -> HTMLResponse:
        return HTMLResponse(_PANEL_HTML)

    async def login(request: Request) -> Response:
        """GET serves the login form; POST validates the token and sets a cookie."""
        token = config.auth_token
        if token is None:
            return RedirectResponse("/", status_code=303)  # auth disabled
        if request.method != "POST":
            return HTMLResponse(_LOGIN_HTML)
        form = await request.form()
        submitted = str(form.get("token", "")).strip()
        if hmac.compare_digest(submitted, token):
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie(
                _COOKIE_NAME,
                _session_value(token),
                max_age=30 * 24 * 3600,
                httponly=True,
                samesite="strict",
                path="/",
            )
            return resp
        return HTMLResponse(
            _LOGIN_HTML.replace("<!--ERR-->", '<p class="err">invalid token</p>'),
            status_code=401,
        )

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

    async def api_metrics(request: Request) -> JSONResponse:
        return JSONResponse(await db.get_metrics_summary())

    async def api_context(request: Request) -> JSONResponse:
        """What the agent is currently drawing on: recall, files, and tools."""
        return JSONResponse(
            {
                "recall": await db.get_latest_recall(),
                "files": await db.get_context_files(),
                "tools": _tools(),
            }
        )

    async def api_chat(request: Request) -> JSONResponse:
        """Submit a user message from the web. Shares the session with the terminal."""
        if session is None:
            return JSONResponse(
                {"error": "chat session not available"}, status_code=503
            )
        try:
            body = await request.json()
        except Exception:
            body = {}
        text = str((body or {}).get("text", "")).strip()
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        await session.submit(text, "web")
        return JSONResponse({"ok": True, "queued": session.depth()})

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
        Route("/login", login, methods=["GET", "POST"]),
        Route("/api/state", api_state),
        Route("/api/episodes", api_episodes),
        Route("/api/approvals", api_approvals),
        Route("/api/approvals/{approval_id}", api_resolve, methods=["POST"]),
        Route("/api/routing", api_routing),
        Route("/api/metrics", api_metrics),
        Route("/api/context", api_context),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/events", sse_events),
    ]
    middleware = []
    if config.auth_token:
        middleware.append(Middleware(TokenAuthMiddleware, token=config.auth_token))
    return Starlette(routes=routes, middleware=middleware)


_LOGIN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Personal Agent — Sign in</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #0d1117; color: #c9d1d9; }
  form { width: min(320px, 88vw); padding: 24px; border: 1px solid #30363d;
         border-radius: 12px; background: #161b22; }
  h1 { font-size: 16px; margin: 0 0 16px; color: #e6edf3; }
  input { width: 100%; box-sizing: border-box; font: inherit; padding: 10px;
          border-radius: 8px; border: 1px solid #30363d; background: #0d1117;
          color: #c9d1d9; margin-bottom: 12px; }
  button { width: 100%; font: inherit; cursor: pointer; padding: 10px;
           border-radius: 8px; border: 1px solid #1f6feb; background: #1f6feb22;
           color: #c9d1d9; }
  .err { color: #f85149; margin: 0 0 12px; }
</style>
</head>
<body>
<form method="post" action="/login">
  <h1>Personal Agent</h1>
  <!--ERR-->
  <input type="password" name="token" placeholder="Panel token" autofocus
         autocomplete="current-password" />
  <button type="submit">Sign in</button>
</form>
</body>
</html>
"""

_PANEL_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Personal Agent — Panel</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #0d1117; color: #c9d1d9; }
  header { padding: 10px 16px; border-bottom: 1px solid #21262d; display: flex;
           gap: 10px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0 8px 0 0; color: #e6edf3; }
  .pill { padding: 2px 8px; border-radius: 10px; background: #161b22;
          border: 1px solid #30363d; font-size: 12px; white-space: nowrap; }
  .pill b { color: #e6edf3; }
  .pill.stub { opacity: 0.55; }
  #conn.live { color: #3fb950; } #conn.work { color: #d29922; }
  main { display: grid; grid-template-columns: 1fr 380px; height: calc(100vh - 49px); }
  #chat-col { display: flex; flex-direction: column; border-right: 1px solid #21262d; min-width: 0; }
  #rail { overflow-y: auto; }
  section { padding: 12px 16px; }
  #rail section { border-bottom: 1px solid #161b22; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
       color: #8b949e; margin: 0 0 10px; }
  /* chat */
  #transcript { flex: 1; overflow-y: auto; padding: 12px 16px; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 80%; padding: 8px 11px; border-radius: 10px; white-space: pre-wrap; word-break: break-word; }
  .msg .who { font-size: 11px; color: #8b949e; margin-bottom: 2px; }
  .msg.user { align-self: flex-end; background: #1f6feb22; border: 1px solid #1f6feb55; }
  .msg.assistant { align-self: flex-start; background: #161b22; border: 1px solid #30363d; }
  #status { padding: 0 16px; min-height: 18px; color: #d29922; font-size: 12px; }
  #status.err { color: #f85149; }
  #composer { display: flex; gap: 8px; padding: 12px 16px; border-top: 1px solid #21262d; }
  #msg { flex: 1; font: inherit; padding: 8px 10px; border-radius: 8px;
         border: 1px solid #30363d; background: #0d1117; color: #c9d1d9; }
  /* shared */
  .approval { border: 1px solid #30363d; border-radius: 8px; padding: 10px;
              margin-bottom: 10px; background: #161b22; }
  .approval .tool { color: #e6edf3; font-weight: 600; }
  .approval .args { color: #8b949e; font-size: 12px; word-break: break-all; margin: 4px 0 8px; }
  .tier { font-size: 11px; padding: 1px 6px; border-radius: 8px; border: 1px solid #30363d; }
  .tier.side_effect { color: #d29922; } .tier.destructive { color: #f85149; }
  .tier.read_only { color: #3fb950; }
  .btns { display: flex; gap: 6px; margin-top: 8px; }
  button { font: inherit; cursor: pointer; border-radius: 6px; padding: 6px 11px;
           border: 1px solid #30363d; background: #21262d; color: #c9d1d9; }
  button.once { border-color: #2ea043; } button.always { border-color: #1f6feb; }
  button.deny { border-color: #da3633; }
  button:disabled { opacity: .5; cursor: default; }
  .empty { color: #6e7681; font-style: italic; }
  .row { padding: 3px 0; word-break: break-all; }
  .row .tag { color: #8b949e; }
  .row .path { color: #79c0ff; }
  .recall-q { color: #8b949e; margin-bottom: 4px; }
  .recall-hit { padding: 2px 0; color: #a5d6ff; }
  .tool-row { display: flex; gap: 6px; align-items: baseline; padding: 2px 0; }
  .tool-row .nm { color: #e6edf3; }
  .tool-row .cs { color: #79c0ff; font-size: 11px; }
  .ev { padding: 3px 0; border-bottom: 1px solid #161b22; white-space: pre-wrap; word-break: break-word; font-size: 12px; }
  .ev .k { display: inline-block; min-width: 120px; color: #58a6ff; }
  .ev .k.approval_request { color: #d29922; } .ev .k.approval_resolved { color: #3fb950; }
  .ev .k.tool_call { color: #a371f7; } .ev .k.user_msg { color: #e6edf3; }
  .ev .k.context_file { color: #79c0ff; } .ev .k.turn_metrics { color: #6e7681; }
  #feed { display: flex; flex-direction: column; max-height: 260px; overflow-y: auto; }
  /* mobile: chat full-width, rail becomes a slide-in drawer reachable via the
     header toggle (which also badges pending approvals so you notice them) */
  #rail-toggle { display: none; }
  #rail-toggle.pending { border-color: #d29922; color: #d29922; }
  @media (max-width: 820px) {
    main { grid-template-columns: 1fr; }
    #chat-col { border-right: none; }
    #rail { position: fixed; top: 49px; right: 0; bottom: 0; width: min(380px, 92vw);
            background: #0d1117; border-left: 1px solid #21262d; z-index: 30;
            transform: translateX(100%); transition: transform .2s ease; }
    #rail.open { transform: none; }
    #rail-toggle { display: inline-block; margin-left: auto; }
    .msg { max-width: 92%; }
  }
</style>
</head>
<body>
<header>
  <h1>Personal Agent</h1>
  <span class="pill">model <b id="model">…</b></span>
  <span class="pill">turns <b id="m-turns">0</b></span>
  <span class="pill">tokens <b id="m-tokens">0</b></span>
  <span class="pill">tools <b id="m-tools">0</b><span id="m-denied"></span></span>
  <span class="pill">avg <b id="m-latency">–</b></span>
  <span class="pill stub" title="Available once the M2 router exists">routing: M2 (stub)</span>
  <span class="pill" id="conn">connecting…</span>
  <button id="rail-toggle" class="pill" type="button">Panel</button>
</header>
<main>
  <section id="chat-col">
    <h2 style="padding:12px 16px 0;margin:0;">Chat</h2>
    <div id="transcript"><div class="empty">No messages yet. Say hello below.</div></div>
    <div id="status"></div>
    <form id="composer">
      <input id="msg" type="text" autocomplete="off" placeholder="Message the agent…" />
      <button id="send" type="submit">Send</button>
    </form>
  </section>
  <aside id="rail">
    <section>
      <h2>Approvals</h2>
      <div id="approvals-list"><div class="empty">none pending</div></div>
    </section>
    <section>
      <h2>In context</h2>
      <div id="recall"><div class="empty">no recall yet</div></div>
      <div id="files" style="margin-top:8px;"></div>
    </section>
    <section>
      <h2>Tools</h2>
      <div id="tools"><div class="empty">none</div></div>
    </section>
    <section>
      <h2>Live feed</h2>
      <div id="feed"></div>
    </section>
  </aside>
</main>
<script>
const feed = document.getElementById('feed');
const conn = document.getElementById('conn');
const transcript = document.getElementById('transcript');
const statusEl = document.getElementById('status');
let working = false;
let chatEnabled = true;

function esc(s){ return (s==null?'':String(s)).replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function fmt(n){ return (n==null?0:n).toLocaleString(); }

function setStatus(text, isErr){
  statusEl.textContent = text || '';
  statusEl.className = isErr ? 'err' : '';
}
function setWorking(w){
  working = w;
  conn.classList.toggle('work', w);
  if (w) setStatus('agent is working…', false);
  else if (statusEl.className !== 'err') setStatus('', false);
}

function clearTranscriptEmpty(){
  const e = transcript.querySelector('.empty');
  if (e) e.remove();
}
function addChat(role, text, who){
  if (text == null || text === '') return;
  clearTranscriptEmpty();
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = (who ? '<div class="who">'+esc(who)+'</div>' : '') + esc(text);
  transcript.appendChild(div);
  transcript.scrollTop = transcript.scrollHeight;
}

function addEvent(ep){
  if (ep.kind === 'turn_complete' || ep.kind === 'turn_error') return; // control, not a log line
  const div = document.createElement('div');
  div.className = 'ev';
  let summary = ep.payload && (ep.payload.text || ep.payload.tool || ep.payload.path || JSON.stringify(ep.payload));
  if (summary && summary.length > 200) summary = summary.slice(0,200) + '…';
  div.innerHTML = '<span class="k '+esc(ep.kind)+'">'+esc(ep.kind)+'</span>'+esc(summary);
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

function setMetrics(m){
  if (!m || !m.totals) return;
  const t = m.totals;
  document.getElementById('m-turns').textContent = fmt(t.turns);
  document.getElementById('m-tokens').textContent = fmt(t.total_tokens);
  document.getElementById('m-tools').textContent = fmt(t.tool_calls);
  document.getElementById('m-denied').textContent = t.denied ? ' ('+fmt(t.denied)+' denied)' : '';
  document.getElementById('m-latency').textContent = (m.avg_latency_ms != null) ? m.avg_latency_ms+'ms' : '–';
}

function renderContext(ctx){
  const recall = document.getElementById('recall');
  if (ctx.recall && (ctx.recall.hits||[]).length){
    recall.innerHTML = '<div class="recall-q">recalled for: '+esc(ctx.recall.query)+'</div>' +
      ctx.recall.hits.map(h => '<div class="recall-hit">• '+esc(h.length>140?h.slice(0,140)+'…':h)+'</div>').join('');
  } else { recall.innerHTML = '<div class="empty">no recall yet</div>'; }

  const files = document.getElementById('files');
  if ((ctx.files||[]).length){
    files.innerHTML = '<div class="row tag">files read</div>' +
      ctx.files.map(f => '<div class="row"><span class="path">'+esc(f.path)+'</span></div>').join('');
  } else { files.innerHTML = ''; }

  if (ctx.tools) renderTools(ctx.tools);
}

function renderTools(tools){
  const el = document.getElementById('tools');
  if (!tools || !tools.length){ el.innerHTML = '<div class="empty">none</div>'; return; }
  el.innerHTML = tools.map(t =>
    '<div class="tool-row"><span class="nm">'+esc(t.name)+'</span>'+
    '<span class="tier '+esc(t.tier)+'">'+esc(t.tier)+'</span>'+
    (t.context_kind ? '<span class="cs">'+esc(t.context_kind)+'</span>' : '')+'</div>'
  ).join('');
}

async function refreshApprovals(){
  const list = document.getElementById('approvals-list');
  const items = await (await fetch('/api/approvals')).json();
  const toggle = document.getElementById('rail-toggle');
  toggle.textContent = items.length ? 'Panel ('+items.length+')' : 'Panel';
  toggle.classList.toggle('pending', items.length > 0);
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
  refreshApprovals();
}

async function refreshMetrics(){ try { setMetrics(await (await fetch('/api/metrics')).json()); } catch(e){} }
async function refreshContext(){ try { renderContext(await (await fetch('/api/context')).json()); } catch(e){} }

async function send(text){
  if (!chatEnabled){ setStatus('chat session not available (run via agent.main)', true); return; }
  addChat('user', text, 'you');     // optimistic echo; web-origin user_msg events are skipped to avoid a dupe
  setWorking(true);
  try {
    const r = await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({text})
    });
    if (!r.ok){ const b = await r.json().catch(()=>({})); setStatus(b.error || ('error '+r.status), true); setWorking(false); }
  } catch(e){ setStatus(String(e), true); setWorking(false); }
}

async function init(){
  const res = await fetch('/api/state');
  if (res.status === 401){ location.href = '/login'; return; }
  const s = await res.json();
  document.getElementById('rail-toggle').addEventListener('click', () => {
    document.getElementById('rail').classList.toggle('open');
  });
  document.getElementById('model').textContent = s.current_model;
  chatEnabled = s.chat_enabled !== false;
  setMetrics(s.metrics);
  renderContext({recall: s.recall, files: s.context_files, tools: s.tools});
  refreshApprovals();
  // Backfill the transcript from durable history.
  (s.recent_episodes || []).forEach(ep => {
    if (ep.kind === 'user_msg') addChat('user', ep.payload.text, ep.payload.source || 'user');
    else if (ep.kind === 'model_msg' && ep.payload.text && !ep.payload.tool_calls) addChat('assistant', ep.payload.text, 'agent');
  });
  (s.recent_episodes || []).forEach(addEvent);

  const es = new EventSource('/events');
  es.addEventListener('ready', () => { conn.textContent = 'live'; conn.classList.add('live'); });
  es.addEventListener('episode', (e) => {
    const ep = JSON.parse(e.data);
    addEvent(ep);
    if (ep.kind === 'user_msg'){
      setWorking(true);
      // our own web messages are already echoed; render terminal/other-origin ones
      if (ep.payload.source !== 'web') addChat('user', ep.payload.text, ep.payload.source || 'user');
    } else if (ep.kind === 'model_msg' && ep.payload.text && !ep.payload.tool_calls){
      addChat('assistant', ep.payload.text, 'agent');
    } else if (ep.kind === 'turn_complete'){
      setWorking(false); refreshMetrics(); refreshContext();
    } else if (ep.kind === 'turn_error'){
      setWorking(false); setStatus('turn failed: '+esc(ep.payload && ep.payload.error), true);
    } else if (ep.kind === 'approval_request' || ep.kind === 'approval_resolved'){
      refreshApprovals();
    } else if (ep.kind === 'memory_recall' || ep.kind === 'context_file' || ep.kind === 'tool_result'){
      refreshContext();
    }
  });
  es.onerror = () => { conn.textContent = 'reconnecting…'; conn.classList.remove('live'); };

  document.getElementById('composer').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('msg');
    const text = input.value.trim();
    if (!text) return;
    input.value = '';
    send(text);
  });
}
init();
</script>
</body>
</html>
"""
