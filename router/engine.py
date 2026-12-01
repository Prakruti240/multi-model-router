"""The routing engine: gate, score, choose, explain.

Three phases, in this order:

    1. gate   -- remove models that *cannot* serve this request (capability,
                 context window, or quality far below what the request demands)
                 or that the policy *forbids* (budget ceilings, quality floor,
                 provider exclusions). Every removal is recorded with a reason.
    2. score  -- rank what is left (router.scoring).
    3. explain-- return the winner alongside the runners-up, the rejections,
                 and the cost of the flagship alternative.

The explanation is not decoration. A router that cannot say why it chose a
model is a router nobody will trust with production traffic, and the second
time it makes a surprising choice someone will turn it off.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from router.features import RequestFeatures, RequestSpec, extract
from router.policy import Policy, PolicySet
from router.registry import ModelRegistry, ModelSpec
from router.scoring import (
    DEFICIT_TOLERANCE,
    ScoredCandidate,
    build_candidate,
    score_candidates,
)


class NoEligibleModel(RuntimeError):
    """No model survived the gates.

    Carries the per-model reasons so the caller can see whether the fix is a
    looser policy, an enabled model, or a smaller request -- rather than just
    'routing failed'.
    """

    def __init__(self, message: str, rejections: Sequence["Rejection"]) -> None:
        super().__init__(message)
        self.rejections = list(rejections)


@dataclass(frozen=True)
class Rejection:
    model_id: str
    reason: str
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"model_id": self.model_id, "reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class Baseline:
    """The 'just always use the best model' counterfactual.

    Savings are measured against a concrete alternative -- the most expensive
    enabled model that could have served this request -- rather than asserted.
    An unfalsifiable savings number is worth nothing.
    """

    model_id: str | None
    est_cost_usd: float
    savings_usd: float
    savings_pct: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "est_cost_usd": round(self.est_cost_usd, 8),
            "savings_usd": round(self.savings_usd, 8),
            "savings_pct": round(self.savings_pct, 2),
        }


@dataclass(frozen=True)
class RoutingDecision:
    policy: Policy
    features: RequestFeatures
    chosen: ScoredCandidate
    runners_up: tuple[ScoredCandidate, ...]
    rejections: tuple[Rejection, ...]
    baseline: Baseline

    @property
    def model_id(self) -> str:
        return self.chosen.model_id

    @property
    def spec(self) -> ModelSpec:
        return self.chosen.spec

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider": self.spec.provider,
            "model_name": self.spec.model_name,
            "display_name": self.spec.display_name,
            "policy": self.policy.as_dict(),
            "request": {
                "task": self.features.task,
                "task_source": self.features.task_source,
                "complexity": self.features.complexity,
                "tier": self.features.tier(),
                "required_quality": self.features.required_quality,
                "required_capabilities": sorted(self.features.required_capabilities),
                "est_input_tokens": self.features.est_input_tokens,
                "est_output_tokens": self.features.est_output_tokens,
                "signals": list(self.features.signals),
            },
            "chosen": self.chosen.as_dict(),
            "runners_up": [candidate.as_dict() for candidate in self.runners_up],
            "rejected": [rejection.as_dict() for rejection in self.rejections],
            "baseline": self.baseline.as_dict(),
        }


class Router:
    """Stateless routing over a registry and a policy set."""

    def __init__(self, registry: ModelRegistry, policies: PolicySet) -> None:
        self.registry = registry
        self.policies = policies

    # -- phase 1: gating ---------------------------------------------------

    def _gate(
        self, features: RequestFeatures, policy: Policy
    ) -> tuple[list[ModelSpec], list[Rejection]]:
        eligible: list[ModelSpec] = []
        rejections: list[Rejection] = []
        constraints = policy.constraints
        needed = features.required_capabilities | constraints.require

        for spec in self.registry.all():
            if not spec.enabled:
                rejections.append(Rejection(spec.id, "disabled", "enabled: false in registry"))
                continue

            if spec.provider in constraints.exclude_providers:
                rejections.append(
                    Rejection(
                        spec.id,
                        "provider_excluded",
                        f"policy {policy.name!r} excludes provider {spec.provider!r}",
                    )
                )
                continue

            missing = spec.missing(needed)
            if missing:
                rejections.append(
                    Rejection(
                        spec.id,
                        "missing_capability",
                        f"lacks {sorted(missing)}",
                    )
                )
                continue

            # The whole prompt plus the whole response has to fit.
            total_tokens = features.est_input_tokens + features.est_output_tokens
            if total_tokens > spec.context_window:
                rejections.append(
                    Rejection(
                        spec.id,
                        "context_window_too_small",
                        f"needs ~{total_tokens} tokens, window is {spec.context_window}",
                    )
                )
                continue
            if features.est_output_tokens > spec.max_output_tokens:
                rejections.append(
                    Rejection(
                        spec.id,
                        "max_output_too_small",
                        f"needs ~{features.est_output_tokens} output tokens, "
                        f"cap is {spec.max_output_tokens}",
                    )
                )
                continue

            quality = spec.quality_for(features.task)

            # The request's own quality floor, independent of any policy. A
            # model this far below what the request demands is not a cheap
            # option, it is a wrong answer -- and no weighting should be able
            # to buy it back. See scoring.DEFICIT_TOLERANCE for the failure
            # this prevents.
            hard_floor = features.required_quality - DEFICIT_TOLERANCE
            if quality < hard_floor:
                rejections.append(
                    Rejection(
                        spec.id,
                        "below_request_quality_bar",
                        f"{quality:.2f} for task {features.task!r} is more than "
                        f"{DEFICIT_TOLERANCE:.2f} below this request's bar of "
                        f"{features.required_quality:.2f}",
                    )
                )
                continue

            if constraints.min_quality is not None and quality < constraints.min_quality:
                rejections.append(
                    Rejection(
                        spec.id,
                        "below_min_quality",
                        f"{quality:.2f} < {constraints.min_quality:.2f} "
                        f"for task {features.task!r}",
                    )
                )
                continue

            if constraints.max_cost_usd is not None:
                cost = spec.cost_usd(
                    features.est_input_tokens, features.est_output_tokens
                )
                if cost > constraints.max_cost_usd:
                    rejections.append(
                        Rejection(
                            spec.id,
                            "over_cost_budget",
                            f"${cost:.6f} > ${constraints.max_cost_usd:.6f}",
                        )
                    )
                    continue

            if constraints.max_latency_ms is not None:
                latency = spec.latency_ms(features.est_output_tokens)
                if latency > constraints.max_latency_ms:
                    rejections.append(
                        Rejection(
                            spec.id,
                            "over_latency_budget",
                            f"{latency:.0f}ms > {constraints.max_latency_ms:.0f}ms",
                        )
                    )
                    continue

            eligible.append(spec)

        return eligible, rejections

    # -- phase 3: the counterfactual ---------------------------------------

    def _baseline(
        self, features: RequestFeatures, chosen_cost: float
    ) -> Baseline:
        """Cost if we had skipped routing and used the priciest capable model.

        Capability and context gates still apply -- comparing against a model
        that physically could not have served the request would inflate the
        saving. Policy constraints deliberately do not apply: the baseline is
        "what naive always-use-the-best routing would have cost", and naive
        routing does not respect your budget ceiling.
        """
        needed = features.required_capabilities
        total_tokens = features.est_input_tokens + features.est_output_tokens
        affordable = [
            spec
            for spec in self.registry.enabled()
            if spec.supports(needed)
            and total_tokens <= spec.context_window
            and features.est_output_tokens <= spec.max_output_tokens
        ]
        if not affordable:
            return Baseline(None, 0.0, 0.0, 0.0)

        worst = max(
            affordable,
            key=lambda spec: (
                spec.cost_usd(features.est_input_tokens, features.est_output_tokens),
                spec.id,
            ),
        )
        baseline_cost = worst.cost_usd(
            features.est_input_tokens, features.est_output_tokens
        )
        savings = baseline_cost - chosen_cost
        pct = (savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0
        return Baseline(worst.id, baseline_cost, savings, pct)

    # -- public API --------------------------------------------------------

    def route(
        self,
        request: RequestSpec,
        policy_name: str | None = None,
        *,
        features: RequestFeatures | None = None,
    ) -> RoutingDecision:
        """Route a request.

        `features` lets a caller supply pre-computed features -- used by the
        runtime to inject compressed token counts without re-deriving the
        signals from compressed text. Omit it and they are derived here.
        """
        policy = self.policies.get(policy_name)
        if features is None:
            features = extract(request)
        eligible, rejections = self._gate(features, policy)

        if not eligible:
            raise NoEligibleModel(
                f"no model satisfies policy {policy.name!r} for this request "
                f"(task={features.task}, complexity={features.complexity}, "
                f"needs={sorted(features.required_capabilities)})",
                rejections,
            )

        scored = score_candidates(
            [build_candidate(spec, features) for spec in eligible], features, policy
        )
        chosen = scored[0]
        return RoutingDecision(
            policy=policy,
            features=features,
            chosen=chosen,
            runners_up=tuple(scored[1:]),
            rejections=tuple(rejections),
            baseline=self._baseline(features, chosen.candidate.est_cost_usd),
        )

    def route_all_policies(self, request: RequestSpec) -> dict[str, RoutingDecision | NoEligibleModel]:
        """Route the same request under every policy.

        The comparison is the fastest way to see that the weights actually do
        something -- and the fastest way to catch a policy that has collapsed
        into picking the same model as everything else.
        """
        out: dict[str, RoutingDecision | NoEligibleModel] = {}
        for name in self.policies.names():
            try:
                out[name] = self.route(request, name)
            except NoEligibleModel as exc:
                out[name] = exc
        return out
