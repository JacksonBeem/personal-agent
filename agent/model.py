"""Model access.

This wraps a chat model behind a tiny :class:`ChatModel` protocol that returns a
normalised :class:`ModelTurn` (text + tool calls). The protocol is the *seam*
that lets tests inject a deterministic fake model instead of hitting a live LLM —
the agent loop only ever talks to ``ChatModel``.

Two production implementations:

* :class:`OpenAICompatModel` — one OpenAI-compatible endpoint (Ollama, OpenAI,
  any compatible provider).
* :class:`ModelRouter` — OpenClaw-style failover across an ordered list of
  models: try the first, fall through to the next on error. ``build_model``
  picks a single client or a router from config.

NOTE: this module is not in the original spec's file list. It was added so the
loop has a clean, mockable model boundary (the spec requires hermetic tests but
LLM output is non-deterministic).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agent.config import Config

log = logging.getLogger("agent.model")


@dataclass
class ToolCall:
    """A single tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    """One model response: free text and/or a list of tool calls.

    ``usage`` carries the provider's token accounting for this single response
    when available (prompt/completion/total). It is ``None`` for backends that
    do not report it (e.g. the test fakes), and the loop sums it across the
    turn's iterations for the metrics panel.
    """

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] | None = None


@runtime_checkable
class ChatModel(Protocol):
    async def complete(
        self, messages: list[dict], tools: list[dict]
    ) -> ModelTurn: ...


class OpenAICompatModel:
    """`ChatModel` backed by any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self, base_url: str, api_key: str, model_name: str, *, label: str | None = None
    ) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._model = model_name
        self.label = label or model_name

    async def complete(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=tools or None,  # the API rejects an empty tools list
            tool_choice="auto" if tools else None,
        )
        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(
                ToolCall(id=call.id, name=call.function.name, arguments=arguments)
            )
        usage = None
        if response.usage is not None:
            usage = {
                "prompt_tokens": int(getattr(response.usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(
                    getattr(response.usage, "completion_tokens", 0) or 0
                ),
                "total_tokens": int(getattr(response.usage, "total_tokens", 0) or 0),
            }
        return ModelTurn(text=message.content, tool_calls=tool_calls, usage=usage)


class OllamaModel(OpenAICompatModel):
    """Convenience wrapper: the primary model from config (Ollama by default)."""

    def __init__(self, config: "Config") -> None:
        super().__init__(
            config.base_url, config.api_key, config.model_name, label=config.model_name
        )


class ModelRouter:
    """Try an ordered list of models, failing over to the next on error.

    The first client that returns wins. If every client raises, the collected
    errors are re-raised so the failure is visible (not silently swallowed).
    """

    def __init__(self, clients: list[ChatModel]) -> None:
        if not clients:
            raise ValueError("ModelRouter requires at least one client")
        self._clients = clients

    async def complete(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        errors: list[str] = []
        for client in self._clients:
            label = getattr(client, "label", client.__class__.__name__)
            try:
                return await client.complete(messages, tools)
            except Exception as exc:  # any failure -> fail over to the next model
                log.warning("model %r failed (%s); trying next", label, exc)
                errors.append(f"{label}: {exc!r}")
        raise RuntimeError("all models failed: " + "; ".join(errors))


def build_model(config: "Config") -> ChatModel:
    """Build a single model or a failover router from config's model chain."""
    clients: list[ChatModel] = [
        OpenAICompatModel(spec.base_url, spec.api_key, spec.name, label=spec.name)
        for spec in config.model_chain
    ]
    return clients[0] if len(clients) == 1 else ModelRouter(clients)
