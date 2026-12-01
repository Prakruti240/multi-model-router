"""The model registry: every model the router is allowed to consider.

The registry is deliberately dumb data. It knows what a model costs, how fast
it is, what it can do, and how much we trust it -- and nothing about routing.
That separation is what lets you reprice a model, take one out of rotation, or
add a brand-new provider by editing YAML rather than touching the engine.

Validation is strict and loud on purpose. A typo'd capability name or a missing
price would not crash the router; it would quietly skew every routing decision
afterwards. Those are the expensive bugs, so they fail at load time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# The closed set of capability names. Anything outside this is a typo, and a
# typo'd capability silently makes a model ineligible forever -- so it raises.
KNOWN_CAPABILITIES = frozenset(
    {
        "vision",
        "tool_use",
        "json_mode",
        "streaming",
        "long_context",
        "adaptive_thinking",
        "effort_control",
        "fast_mode",
        "refusal_fallback",
        "mid_conversation_system",
    }
)

# Task labels the quality_by_task map may key on. Kept in sync with
# features.TASKS; validated here so a misspelled task label can't sit in the
# registry pretending to be a quality override that never applies.
KNOWN_TASKS = frozenset(
    {"chat", "code", "reasoning", "extraction", "translation", "creative"}
)


class RegistryError(ValueError):
    """Raised when the registry file is malformed or internally inconsistent."""


@dataclass(frozen=True)
class ModelSpec:
    """One routable model.

    `id` is the router's key (stable, yours to choose). `model_name` is the
    string the provider's API expects. They differ on purpose: `opus-5` and
    `opus-5-fast` are two routing choices that send the same `claude-opus-5`
    wire name with different request parameters.
    """

    id: str
    provider: str
    model_name: str
    display_name: str
    price_in_per_mtok: float
    price_out_per_mtok: float
    context_window: int
    max_output_tokens: int
    ttft_ms: float
    output_tokens_per_sec: float
    quality: float
    quality_by_task: dict[str, float] = field(default_factory=dict)
    capabilities: frozenset[str] = frozenset()
    extra: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Exact cost of a request of this shape, at this model's rates."""
        return (
            input_tokens * self.price_in_per_mtok
            + output_tokens * self.price_out_per_mtok
        ) / 1_000_000

    def latency_ms(self, output_tokens: int) -> float:
        """Modelled end-to-end latency: time to first token, then generation.

        Input length is ignored. It does affect real latency, but far less than
        output length does, and folding in a guess would add noise without
        changing the ordering this is used for.
        """
        if self.output_tokens_per_sec <= 0:
            raise RegistryError(
                f"model {self.id!r}: output_tokens_per_sec must be > 0"
            )
        return self.ttft_ms + (output_tokens / self.output_tokens_per_sec) * 1000.0

    def quality_for(self, task: str) -> float:
        """Trust in this model for a specific kind of work.

        Falls back to the general score when a task has no override, so a new
        task label degrades to "use the general number" instead of erroring.
        """
        return self.quality_by_task.get(task, self.quality)

    def supports(self, capabilities: frozenset[str]) -> bool:
        return capabilities <= self.capabilities

    def missing(self, capabilities: frozenset[str]) -> frozenset[str]:
        return frozenset(capabilities) - self.capabilities


def _require(raw: dict[str, Any], key: str, model_id: str) -> Any:
    if key not in raw:
        raise RegistryError(f"model {model_id!r}: missing required field {key!r}")
    return raw[key]


def _spec_from_dict(raw: dict[str, Any]) -> ModelSpec:
    if not isinstance(raw, dict):
        raise RegistryError(f"each entry under 'models' must be a mapping, got {type(raw).__name__}")

    model_id = str(raw.get("id") or "").strip()
    if not model_id:
        raise RegistryError("every model needs a non-empty 'id'")

    capabilities = frozenset(str(c) for c in raw.get("capabilities") or [])
    unknown = capabilities - KNOWN_CAPABILITIES
    if unknown:
        raise RegistryError(
            f"model {model_id!r}: unknown capabilities {sorted(unknown)}. "
            f"Known: {sorted(KNOWN_CAPABILITIES)}"
        )

    quality_by_task = {str(k): float(v) for k, v in (raw.get("quality_by_task") or {}).items()}
    unknown_tasks = set(quality_by_task) - KNOWN_TASKS
    if unknown_tasks:
        raise RegistryError(
            f"model {model_id!r}: unknown task labels in quality_by_task "
            f"{sorted(unknown_tasks)}. Known: {sorted(KNOWN_TASKS)}"
        )

    spec = ModelSpec(
        id=model_id,
        provider=str(_require(raw, "provider", model_id)),
        model_name=str(_require(raw, "model_name", model_id)),
        display_name=str(raw.get("display_name") or model_id),
        price_in_per_mtok=float(_require(raw, "price_in_per_mtok", model_id)),
        price_out_per_mtok=float(_require(raw, "price_out_per_mtok", model_id)),
        context_window=int(_require(raw, "context_window", model_id)),
        max_output_tokens=int(_require(raw, "max_output_tokens", model_id)),
        ttft_ms=float(_require(raw, "ttft_ms", model_id)),
        output_tokens_per_sec=float(_require(raw, "output_tokens_per_sec", model_id)),
        quality=float(_require(raw, "quality", model_id)),
        quality_by_task=quality_by_task,
        capabilities=capabilities,
        extra=dict(raw.get("extra") or {}),
        enabled=bool(raw.get("enabled", True)),
    )

    for name, value in (
        ("price_in_per_mtok", spec.price_in_per_mtok),
        ("price_out_per_mtok", spec.price_out_per_mtok),
        ("ttft_ms", spec.ttft_ms),
    ):
        if value < 0:
            raise RegistryError(f"model {spec.id!r}: {name} must be >= 0, got {value}")
    if spec.output_tokens_per_sec <= 0:
        raise RegistryError(
            f"model {spec.id!r}: output_tokens_per_sec must be > 0, "
            f"got {spec.output_tokens_per_sec}"
        )
    for name, value in (
        ("context_window", spec.context_window),
        ("max_output_tokens", spec.max_output_tokens),
    ):
        if value <= 0:
            raise RegistryError(f"model {spec.id!r}: {name} must be > 0, got {value}")
    if spec.max_output_tokens > spec.context_window:
        raise RegistryError(
            f"model {spec.id!r}: max_output_tokens ({spec.max_output_tokens}) "
            f"exceeds context_window ({spec.context_window})"
        )

    for label, value in [("quality", spec.quality), *quality_by_task.items()]:
        if not 0.0 <= value <= 1.0:
            raise RegistryError(
                f"model {spec.id!r}: quality {label!r} must be in [0, 1], got {value}"
            )

    return spec


class ModelRegistry:
    """An ordered, validated, immutable collection of ModelSpecs."""

    def __init__(self, specs: list[ModelSpec]) -> None:
        if not specs:
            raise RegistryError("registry is empty -- there is nothing to route to")
        seen: dict[str, int] = {}
        for index, spec in enumerate(specs):
            if spec.id in seen:
                raise RegistryError(
                    f"duplicate model id {spec.id!r} (entries "
                    f"{seen[spec.id]} and {index})"
                )
            seen[spec.id] = index
        self._specs = tuple(specs)
        self._by_id = {spec.id: spec for spec in specs}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRegistry:
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raise RegistryError("registry file must contain a top-level 'models' list")
        return cls([_spec_from_dict(raw) for raw in raw_models])

    @classmethod
    def load(cls, path: str | Path) -> ModelRegistry:
        path = Path(path)
        if not path.is_file():
            raise RegistryError(f"model registry not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        try:
            return cls.from_dict(data)
        except RegistryError as exc:
            raise RegistryError(f"{path}: {exc}") from exc

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self):
        return iter(self._specs)

    def all(self) -> tuple[ModelSpec, ...]:
        return self._specs

    def enabled(self) -> tuple[ModelSpec, ...]:
        return tuple(spec for spec in self._specs if spec.enabled)

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._by_id[model_id]
        except KeyError:
            raise RegistryError(
                f"unknown model id {model_id!r}; known: {sorted(self._by_id)}"
            ) from None

    def providers(self) -> frozenset[str]:
        return frozenset(spec.provider for spec in self._specs)
