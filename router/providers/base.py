"""The provider seam.

A provider knows how to execute a request against one vendor's API. It does
not make routing decisions and never sees a policy -- it is handed a ModelSpec
the engine already chose and told to run it.

Keeping the seam this narrow is what makes the registry's multi-provider claim
real rather than aspirational: adding a vendor means one class and one YAML
block, with no change to gating, scoring, or telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from router.registry import ModelSpec


class ProviderError(RuntimeError):
    """A provider could not complete the request."""


class ProviderNotConfigured(ProviderError):
    """The provider exists but has no credentials or endpoint configured."""


@dataclass(frozen=True)
class CompletionResult:
    """What actually happened, as opposed to what we estimated."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    stop_reason: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 8),
            "stop_reason": self.stop_reason,
            "meta": self.meta,
        }


@runtime_checkable
class LLMProvider(Protocol):
    """Executes a prompt against a specific model."""

    name: str

    async def complete(
        self,
        *,
        spec: ModelSpec,
        prompt: str,
        system: str | None = None,
        max_output_tokens: int = 4096,
        effort: str | None = None,
    ) -> CompletionResult: ...
