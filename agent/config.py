"""Configuration loading.

`config.toml` is read once at startup into a frozen :class:`Config`. Missing
files or required keys fail loudly with a clear message rather than producing a
half-initialised agent.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from typing import Any


class ConfigError(Exception):
    """Raised when the config file is missing or malformed."""


@dataclass(frozen=True)
class MCPServerConfig:
    """One MCP server to launch over stdio."""

    name: str
    command: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class ModelSpec:
    """One model endpoint in the failover chain."""

    name: str
    base_url: str
    api_key: str


@dataclass(frozen=True)
class Config:
    model_name: str
    base_url: str
    api_key: str
    model_chain: tuple[ModelSpec, ...]  # primary first, then fallbacks
    max_iterations: int
    auto_approve_tiers: tuple[str, ...]
    mcp_servers: tuple[MCPServerConfig, ...]
    memory_enabled: bool
    recall_limit: int
    resolver_kind: str  # "terminal" | "web" | "both"
    web_enabled: bool
    web_port: int
    # Shared panel token. When set, every panel request must present it (login
    # cookie or Bearer header). None disables auth — only safe on a loopback
    # bind, which is the default. See agent/web.py.
    auth_token: str | None


def _require(table: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in table:
        raise ConfigError(f"missing required key '{key}' in [{ctx}] of config")
    return table[key]


def load_config(path: str = "config.toml") -> Config:
    """Load and validate `config.toml` into a :class:`Config`."""
    if not os.path.exists(path):
        raise ConfigError(f"config file not found: {path!r}")

    with open(path, "rb") as handle:
        data = tomllib.load(handle)

    model = data.get("model", {})
    gate = data.get("gate", {})
    agent = data.get("agent", {})
    mcp = data.get("mcp", {})
    memory = data.get("memory", {})
    web = data.get("web", {})

    servers_raw = mcp.get("servers", [])
    if not servers_raw:
        raise ConfigError("config must define at least one [[mcp.servers]] entry")

    servers = tuple(
        MCPServerConfig(
            name=_require(server, "name", "mcp.servers"),
            command=_require(server, "command", "mcp.servers"),
            args=tuple(server.get("args", [])),
        )
        for server in servers_raw
    )

    # Model chain: the [model] table is the primary; [[model.fallbacks]] follow
    # in order. Fallbacks inherit base_url/api_key from the primary if omitted.
    primary_name = _require(model, "name", "model")
    primary_base_url = _require(model, "base_url", "model")
    primary_api_key = model.get("api_key", "ollama")
    chain = [ModelSpec(primary_name, primary_base_url, primary_api_key)]
    for fallback in model.get("fallbacks", []):
        chain.append(
            ModelSpec(
                name=_require(fallback, "name", "model.fallbacks"),
                base_url=fallback.get("base_url", primary_base_url),
                api_key=fallback.get("api_key", primary_api_key),
            )
        )

    resolver_kind = str(gate.get("resolver", "terminal")).lower()
    if resolver_kind not in ("terminal", "web", "both"):
        raise ConfigError(
            f"[gate] resolver must be 'terminal', 'web', or 'both', got "
            f"{resolver_kind!r}"
        )
    web_enabled = bool(web.get("enabled", False))
    if resolver_kind in ("web", "both") and not web_enabled:
        raise ConfigError(
            f"resolver = {resolver_kind!r} requires [web] enabled = true (the "
            "panel is an approval surface)"
        )

    # The env var wins over the file so the secret need not live in config.toml.
    auth_token = (os.environ.get("AGENT_PANEL_TOKEN") or web.get("auth_token") or "")
    auth_token = auth_token.strip() or None

    return Config(
        model_name=primary_name,
        base_url=primary_base_url,
        api_key=primary_api_key,
        model_chain=tuple(chain),
        max_iterations=int(agent.get("max_iterations", 8)),
        auto_approve_tiers=tuple(gate.get("auto_approve_tiers", ["read_only"])),
        mcp_servers=servers,
        memory_enabled=bool(memory.get("enabled", True)),
        recall_limit=int(memory.get("recall_limit", 5)),
        resolver_kind=resolver_kind,
        web_enabled=web_enabled,
        web_port=int(web.get("port", 8765)),
        auth_token=auth_token,
    )
