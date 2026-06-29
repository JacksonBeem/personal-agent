# Hosting the Personal Agent on your desktop

Goal: run the agent on your GPU desktop and use the web panel from any of your
devices (phone, laptop), at home and away — securely.

## How it stays secure

Two independent gates, and the app never listens on a public interface:

1. **Tailscale (network layer).** The panel is bound to **loopback only**
   (`127.0.0.1`). `tailscale serve` proxies your private tailnet to it over
   **HTTPS**. Only devices enrolled in *your* tailnet can reach it, and the
   traffic is encrypted (WireGuard + TLS). There is **no raw LAN exposure** and
   **no firewall rule** to open.
2. **Panel token (app layer).** A shared token is required on every request
   (login cookie in the browser, `Authorization: Bearer` for scripts). This is
   defense-in-depth: even a compromised tailnet device still can't authorize a
   destructive tool call without the token.

One URL works **both home and away**: `https://<machine>.<tailnet>.ts.net`.
Tailscale uses a direct LAN path when your phone and desktop are on the same
Wi-Fi, and relays/your tunnel when you're away — same address either way.

> Use `tailscale serve` (tailnet-only). **Never `tailscale funnel`** — that
> publishes the panel to the public internet.

---

## 1. Model (Ollama, on the GPU) — *your step*

The agent talks to Ollama on the desktop's own `localhost:11434` (set in
`config.toml [model]`), so Ollama needs **no** network exposure.

Pull a **tool-calling** model sized to your VRAM, then point config at it:

| VRAM | Suggested model |
|------|-----------------|
| ~8 GB | `qwen2.5:7b-instruct` (current default) |
| ~12–16 GB | `qwen2.5:14b-instruct` |
| ~24 GB | `qwen2.5:32b-instruct` |

```powershell
ollama pull qwen2.5:14b-instruct          # pick per the table above
# set [model] name in config.toml to match
ollama ps                                  # confirm the model is GPU-resident
```

**Verify tool calling actually works** (some models / quantizations silently
drop tool calls): start the agent (step 3) and ask something that needs a tool,
e.g. *"how many words are in: the quick brown fox"* — it should call
`text_stats`. If it answers without calling a tool, try another instruct model.

---

## 2. Panel token — *your step*

Generate a strong token and expose it to the agent process via the
`AGENT_PANEL_TOKEN` env var (preferred — keeps the secret out of `config.toml`):

```powershell
# generate one
python -c "import secrets; print(secrets.token_urlsafe(32))"

# for the current shell session:
$env:AGENT_PANEL_TOKEN = "<paste-the-token>"

# OR persist it across reboots (then open a NEW shell so it takes effect):
setx AGENT_PANEL_TOKEN "<paste-the-token>"
```

(Alternatively set `auth_token` under `[web]` in `config.toml`, but the env var
is better.) If no token is set, the panel refuses nothing but stays usable on
loopback only — do **not** expose it via Tailscale without a token.

---

## 3. Run the agent — *your step*

```powershell
cd C:\Users\jbeem\projects\code\personal-agent
.\.venv\Scripts\python.exe -m agent.main
```

On startup it prints whether panel auth is ON and the Tailscale hint. Leave this
window running (manual-launch mode). You can chat right here in the terminal too
— it shares one session with the web panel.

---

## 4. Expose it over Tailscale — *your step*

On the **desktop**:

```powershell
tailscale up                 # once, sign in to your tailnet
tailscale serve --bg 8765    # proxy tailnet HTTPS -> 127.0.0.1:8765, in background
tailscale serve status       # shows the https://<machine>.<tailnet>.ts.net URL
```

(`tailscale serve` syntax varies a little by version — `tailscale serve --help`
if the above differs. The equivalent explicit form is
`tailscale serve --bg http://127.0.0.1:8765`.)

On **each device** (phone, laptop): install the Tailscale app, sign in to the
**same** tailnet, then open the `https://<machine>.<tailnet>.ts.net` URL and
enter the panel token once. Done — it's saved as a cookie for ~30 days.

To stop exposing it later: `tailscale serve --bg off` (or `reset`).

---

## Verify checklist

- [ ] `ollama ps` shows your model GPU-resident; a tool request triggers a tool call.
- [ ] Agent prints **"Panel auth: ON"** at startup.
- [ ] `tailscale serve status` shows the HTTPS URL.
- [ ] From your phone on cellular (away test): the URL loads, asks for the token,
      then chat + approvals work.
- [ ] Hitting the URL **without** the token (e.g. incognito) bounces to the login page.

## Notes / limits

- **Manual launch:** if you close the terminal, the agent stops. (Want
  always-on auto-start on boot? That's a follow-up — a Windows service /
  scheduled task wrapping a headless run mode.)
- **One turn at a time:** multiple devices can connect; turns from all surfaces
  queue through one worker, and approvals show on every connected device.
- **Token rotation = revocation:** with a single shared token, revoking access
  means changing `AGENT_PANEL_TOKEN` and restarting (and removing the device
  from your tailnet). Per-device tokens were deliberately out of scope.
