"""The assembled system: config -> registry -> policies -> router -> providers.

One object that both the HTTP service and the CLI use, so there is exactly one
place where "route, then execute, then record" is defined. If those two
surfaces each wired it up themselves they would drift, and the dashboard would
end up disagreeing with the CLI about what happened.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from router.compression import LEVELS, CompressionResult, compress
from router.engine import NoEligibleModel, Router, RoutingDecision
from router.features import RequestFeatures, RequestSpec, estimate_tokens, extract
from router.policy import PolicySet
from router.providers.base import CompletionResult, ProviderError
from router.providers.factory import ProviderPool
from router.registry import ModelRegistry
from router.settings import Settings, load_settings
from router.telemetry import Telemetry

__all__ = [
    "RouterRuntime",
    "CompletionOutcome",
    "PreparedRequest",
    "NoEligibleModel",
]


@dataclass(frozen=True)
class PreparedRequest:
    """A request after compression, ready to route and send.

    Keeps the original and the compressed text side by side. The engine routes
    on signals from the original; the provider receives the compressed version.
    """

    features: RequestFeatures
    prompt: str
    system: str | None
    prompt_compression: CompressionResult
    system_compression: CompressionResult | None

    @property
    def saved_tokens(self) -> int:
        total = self.prompt_compression.saved_tokens
        if self.system_compression:
            total += self.system_compression.saved_tokens
        return total

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": self.prompt_compression.as_dict(),
            "saved_tokens_total": self.saved_tokens,
        }
        if self.system_compression is not None:
            payload["system"] = self.system_compression.as_dict()
        # The rewritten text itself, so a caller can see exactly what was sent
        # rather than only how much smaller it was. Included only when
        # compression actually changed something -- echoing an unmodified
        # prompt back on every response is pure payload bloat.
        if self.prompt_compression.applied:
            payload["optimized_prompt"] = self.prompt
        if self.system_compression is not None and self.system_compression.applied:
            payload["optimized_system"] = self.system
        return payload


@dataclass(frozen=True)
class CompletionOutcome:
    decision: RoutingDecision
    completion: CompletionResult
    prepared: PreparedRequest | None = None

    def as_dict(self) -> dict[str, Any]:
        decision = self.decision.as_dict()
        estimated = self.decision.chosen.candidate
        completion = self.completion
        if self.prepared is not None:
            decision["compression"] = self.prepared.as_dict()
        return {
            **decision,
            "completion": completion.as_dict(),
            # Estimate-versus-actual is surfaced on every response rather than
            # buried in telemetry: it is the honest health signal for the cost
            # model that drove the decision in the first place.
            "estimate_error": {
                "cost_usd_estimated": round(estimated.est_cost_usd, 8),
                "cost_usd_actual": round(completion.cost_usd, 8),
                "cost_ratio": (
                    round(completion.cost_usd / estimated.est_cost_usd, 3)
                    if estimated.est_cost_usd > 0
                    else None
                ),
                "latency_ms_estimated": round(estimated.est_latency_ms, 1),
                "latency_ms_actual": round(completion.latency_ms, 1),
            },
        }


class RouterRuntime:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        registry: ModelRegistry | None = None,
        policies: PolicySet | None = None,
    ) -> None:
        self.settings = (settings or load_settings()).validated()
        self.registry = registry or ModelRegistry.load(self.settings.models_path)
        self.policies = policies or PolicySet.load(self.settings.policies_path)
        if self.settings.default_policy:
            # Validate eagerly: a typo'd DEFAULT_POLICY should fail at startup,
            # not on the first unrouted request.
            self.policies.get(self.settings.default_policy)
            self.policies.default_name = self.settings.default_policy
        self.router = Router(self.registry, self.policies)
        self.providers = ProviderPool(self.settings)
        self.telemetry = Telemetry(self.settings.telemetry_max_records)

    def prepare(self, request: RequestSpec) -> PreparedRequest:
        """Compress the request and reconcile the token estimates.

        Signals come from the original text (so compression cannot make work
        look easier); `est_input_tokens` comes from the compressed text (so the
        cost estimate matches what will actually be billed).
        """
        level = (request.optimize or self.settings.optimize_prompts).strip()
        if level not in LEVELS:
            raise ValueError(
                f"optimize must be one of {list(LEVELS)}, got {level!r}"
            )

        features = extract(request)
        prompt_result = compress(request.prompt, level)
        system_result = compress(request.system, level) if request.system else None

        prompt = prompt_result.text if prompt_result.applied else request.prompt
        system = request.system
        if system_result is not None and system_result.applied:
            system = system_result.text

        combined = f"{system or ''}\n{prompt}".strip()
        features = replace(features, est_input_tokens=estimate_tokens(combined))

        return PreparedRequest(
            features=features,
            prompt=prompt,
            system=system,
            prompt_compression=prompt_result,
            system_compression=system_result,
        )

    def route_detailed(
        self, request: RequestSpec, policy: str | None = None, *, record: bool = True
    ) -> tuple[RoutingDecision, PreparedRequest]:
        """Decide without calling a model, returning the compression detail too."""
        prepared = self.prepare(request)
        decision = self.router.route(request, policy, features=prepared.features)
        if record:
            self.telemetry.record(
                decision,
                prompt=request.prompt,
                tokens_saved=prepared.saved_tokens,
            )
        return decision, prepared

    def route(
        self, request: RequestSpec, policy: str | None = None, *, record: bool = True
    ) -> RoutingDecision:
        """Decide without calling a model. The explain/dry-run path."""
        return self.route_detailed(request, policy, record=record)[0]

    async def complete(
        self, request: RequestSpec, policy: str | None = None
    ) -> CompletionOutcome:
        """Decide, then execute on the chosen model, then record all of it."""
        prepared = self.prepare(request)
        decision = self.router.route(request, policy, features=prepared.features)
        provider = self.providers.get(decision.spec.provider)
        try:
            completion = await provider.complete(
                spec=decision.spec,
                # The compressed text is what actually goes over the wire.
                prompt=prepared.prompt,
                system=prepared.system,
                max_output_tokens=request.max_output_tokens,
                effort=request.effort,
            )
        except ProviderError as exc:
            # The decision still happened and still cost a routing cycle, so it
            # is recorded with the failure attached. Silently dropping failed
            # routes would make the dashboard's success rate a fiction.
            self.telemetry.record(
                decision,
                error=str(exc),
                prompt=request.prompt,
                tokens_saved=prepared.saved_tokens,
            )
            raise
        self.telemetry.record(
            decision,
            completion=completion,
            prompt=request.prompt,
            tokens_saved=prepared.saved_tokens,
        )
        return CompletionOutcome(
            decision=decision, completion=completion, prepared=prepared
        )

    def describe(self) -> dict[str, Any]:
        return {
            "provider_mode": self.settings.provider_mode,
            "optimize_prompts": self.settings.optimize_prompts,
            "default_policy": self.policies.default_name,
            "models_total": len(self.registry),
            "models_enabled": len(self.registry.enabled()),
            "providers": sorted(self.registry.providers()),
            "policies": self.policies.names(),
        }
