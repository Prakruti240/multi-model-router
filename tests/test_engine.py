"""End-to-end routing behaviour: the gates, the choices, and the explanation."""
from __future__ import annotations

from dataclasses import replace

import pytest

from router.engine import NoEligibleModel, Router
from router.features import RequestSpec, extract
from router.policy import PolicySet
from router.registry import ModelRegistry
from router.scoring import DEFICIT_TOLERANCE
from tests.conftest import HARD_PROMPT, TRIVIAL_PROMPT


@pytest.fixture
def router(registry: ModelRegistry, policies: PolicySet) -> Router:
    return Router(registry, policies)


def reasons(decision) -> dict[str, str]:
    return {r.model_id: r.reason for r in decision.rejections}


class TestTheCoreClaim:
    def test_trivial_request_goes_cheap(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        assert decision.model_id == "haiku-4.5"

    def test_hard_request_escalates(self, router: Router) -> None:
        """The same cost-minimising policy must escalate when the work demands it.

        If cost_saver picked Haiku here too, the router would just be a
        discount coupon rather than a routing decision.
        """
        decision = router.route(RequestSpec(prompt=HARD_PROMPT), "cost_saver")
        assert decision.model_id != "haiku-4.5"
        assert decision.chosen.sufficient

    def test_quality_first_takes_the_top_tier(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=HARD_PROMPT), "quality_first")
        assert decision.model_id == "opus-5"

    def test_quality_first_does_not_pay_the_fast_premium(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=HARD_PROMPT), "quality_first")
        assert decision.model_id != "opus-5-fast"

    def test_policies_actually_disagree(self, router: Router) -> None:
        request = RequestSpec(prompt=HARD_PROMPT)
        picks = {
            name: result.model_id
            for name, result in router.route_all_policies(request).items()
            if not isinstance(result, NoEligibleModel)
        }
        assert len(set(picks.values())) > 1, f"every policy picked the same model: {picks}"

    def test_cheaper_policy_is_never_more_expensive(self, router: Router) -> None:
        request = RequestSpec(prompt=HARD_PROMPT)
        saver = router.route(request, "cost_saver")
        best = router.route(request, "quality_first")
        assert saver.chosen.candidate.est_cost_usd <= best.chosen.candidate.est_cost_usd


class TestHardQualityFloor:
    def test_weak_model_is_gated_not_merely_discounted(self, router: Router) -> None:
        """The failure this gate exists for.

        Under cost_saver (cost weight 0.78) a model scoring zero on quality
        still collects full marks on cost and latency -- enough to win. So
        "cannot plausibly answer this" has to remove the model from the
        candidate set, not just discount it.
        """
        decision = router.route(RequestSpec(prompt=HARD_PROMPT), "cost_saver")
        assert reasons(decision).get("haiku-4.5") == "below_request_quality_bar"

    def test_floor_tracks_the_request(self, router: Router) -> None:
        easy = router.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        hard = router.route(RequestSpec(prompt=HARD_PROMPT), "cost_saver")
        assert "haiku-4.5" not in reasons(easy)
        assert "haiku-4.5" in reasons(hard)

    def test_within_tolerance_survives(self, tiny_policies: PolicySet) -> None:
        """Just under the bar is a discount, not a disqualification."""
        request = RequestSpec(prompt=TRIVIAL_PROMPT)
        bar = extract(request).required_quality

        def registry_at(quality: float) -> ModelRegistry:
            return ModelRegistry.from_dict(
                {
                    "models": [
                        {
                            "id": "solo",
                            "provider": "mock",
                            "model_name": "a",
                            "price_in_per_mtok": 1.0,
                            "price_out_per_mtok": 1.0,
                            "context_window": 100_000,
                            "max_output_tokens": 10_000,
                            "ttft_ms": 100.0,
                            "output_tokens_per_sec": 100.0,
                            "quality": quality,
                        }
                    ]
                }
            )

        inside = Router(registry_at(bar - DEFICIT_TOLERANCE + 0.01), tiny_policies)
        decision = inside.route(request, "cheapest")
        assert decision.model_id == "solo"
        assert decision.chosen.sufficient is False

        outside = Router(registry_at(bar - DEFICIT_TOLERANCE - 0.01), tiny_policies)
        with pytest.raises(NoEligibleModel):
            outside.route(request, "cheapest")


class TestGates:
    def test_disabled_models_are_excluded(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert reasons(decision).get("fable-5") == "disabled"
        assert reasons(decision).get("openai-small") == "disabled"

    def test_missing_capability(self, router: Router) -> None:
        decision = router.route(
            RequestSpec(prompt="Describe this screenshot", has_images=True)
        )
        assert decision.spec.supports(frozenset({"vision"}))

    def test_effort_request_avoids_haiku(self, router: Router) -> None:
        """Haiku 4.5 rejects output_config.effort, so it must not be chosen."""
        decision = router.route(
            RequestSpec(prompt=TRIVIAL_PROMPT, effort="high"), "cost_saver"
        )
        assert decision.model_id != "haiku-4.5"
        assert reasons(decision).get("haiku-4.5") == "missing_capability"

    def test_context_window(self, router: Router) -> None:
        # ~250k input tokens: past Haiku's 200k window, so it is gated either
        # on the window itself or on the long_context capability it lacks.
        decision = router.route(
            RequestSpec(prompt="x " * 500_000, task="extraction"), "balanced"
        )
        assert reasons(decision).get("haiku-4.5") in {
            "context_window_too_small",
            "missing_capability",
        }
        assert decision.spec.context_window >= 1_000_000

    def test_cost_ceiling_refuses_an_unaffordable_request(self, router: Router) -> None:
        """A quarter-million-token request costs ~$0.50 on the cheapest model
        that can hold it, which blows cost_saver's $0.05 per-request ceiling.

        Refusing is right: the alternative is a policy named cost_saver
        quietly spending 10x its own budget.
        """
        with pytest.raises(NoEligibleModel) as exc:
            router.route(
                RequestSpec(prompt="x " * 500_000, task="extraction"), "cost_saver"
            )
        assert "over_cost_budget" in {r.reason for r in exc.value.rejections}

    def test_max_output_cap(self, tiny_registry: ModelRegistry, tiny_policies: PolicySet) -> None:
        decision = Router(tiny_registry, tiny_policies).route(
            RequestSpec(
                prompt=TRIVIAL_PROMPT,
                max_output_tokens=9_000,
                expected_output_tokens=9_000,
            ),
            "cheapest",
        )
        assert reasons(decision)["cheap"] == "max_output_too_small"
        assert decision.model_id == "mid"

    def test_provider_exclusion(self, router: Router) -> None:
        with pytest.raises(NoEligibleModel) as exc:
            router.route(RequestSpec(prompt=TRIVIAL_PROMPT), "local_only")
        # local-8b ships disabled, so local_only has nowhere to go -- and
        # failing loudly is the point: the alternative is silently sending
        # data to a provider the policy forbade.
        kinds = {r.reason for r in exc.value.rejections}
        assert "provider_excluded" in kinds
        assert "disabled" in kinds

    def test_local_only_works_once_a_local_model_exists(
        self, registry: ModelRegistry, policies: PolicySet
    ) -> None:
        enabled = ModelRegistry(
            [
                replace(spec, enabled=True) if spec.id == "local-8b" else spec
                for spec in registry
            ]
        )
        decision = Router(enabled, policies).route(
            RequestSpec(prompt=TRIVIAL_PROMPT), "local_only"
        )
        assert decision.model_id == "local-8b"
        assert decision.chosen.candidate.est_cost_usd == 0.0

    def test_min_quality_gate(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=HARD_PROMPT), "quality_first")
        gated = reasons(decision)
        assert gated.get("sonnet-5") == "below_min_quality"

    def test_cost_ceiling_gate(self, registry: ModelRegistry) -> None:
        # A trivial request costs ~$0.0015 on Haiku and ~$0.0029 on Sonnet, so
        # this ceiling admits exactly the cheapest model.
        ceiling = 0.002
        policies = PolicySet.from_dict(
            {
                "policies": {
                    "pinched": {
                        "weights": {"quality": 1},
                        "constraints": {"max_cost_usd": ceiling},
                    }
                }
            }
        )
        decision = Router(registry, policies).route(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert "over_cost_budget" in set(reasons(decision).values())
        assert decision.chosen.candidate.est_cost_usd <= ceiling
        # Note the inversion: a quality-maximising policy lands on the cheapest
        # model because the budget gated everything better away. The constraint
        # beat the preference, which is what a hard constraint is for.
        assert decision.model_id == "haiku-4.5"

    def test_latency_ceiling_gate(self, registry: ModelRegistry) -> None:
        policies = PolicySet.from_dict(
            {
                "policies": {
                    "snappy": {
                        "weights": {"quality": 1},
                        "constraints": {"max_latency_ms": 2500},
                    }
                }
            }
        )
        decision = Router(registry, policies).route(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert decision.chosen.candidate.est_latency_ms <= 2500
        assert "over_latency_budget" in set(reasons(decision).values())

    def test_impossible_request_fails_with_reasons(self, router: Router) -> None:
        policies = PolicySet.from_dict(
            {
                "policies": {
                    "impossible": {
                        "weights": {"cost": 1},
                        "constraints": {"min_quality": 0.999},
                    }
                }
            }
        )
        with pytest.raises(NoEligibleModel) as exc:
            Router(router.registry, policies).route(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert exc.value.rejections
        assert all(r.reason for r in exc.value.rejections)
        # The detail is the actionable part -- it says what to change.
        assert any(r.detail for r in exc.value.rejections)


class TestBaseline:
    def test_savings_are_positive_when_a_cheaper_model_is_chosen(
        self, router: Router
    ) -> None:
        decision = router.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        baseline = decision.baseline
        assert baseline.model_id == "opus-5-fast"
        assert baseline.est_cost_usd > decision.chosen.candidate.est_cost_usd
        assert baseline.savings_pct > 50

    def test_no_savings_when_there_is_nothing_cheaper(
        self, tiny_policies: PolicySet
    ) -> None:
        """With one model, routing cannot save anything -- and must not claim to."""
        registry = ModelRegistry.from_dict(
            {
                "models": [
                    {
                        "id": "solo",
                        "provider": "mock",
                        "model_name": "a",
                        "price_in_per_mtok": 5.0,
                        "price_out_per_mtok": 25.0,
                        "context_window": 100_000,
                        "max_output_tokens": 10_000,
                        "ttft_ms": 100.0,
                        "output_tokens_per_sec": 100.0,
                        "quality": 0.9,
                    }
                ]
            }
        )
        decision = Router(registry, tiny_policies).route(
            RequestSpec(prompt=TRIVIAL_PROMPT), "cheapest"
        )
        assert decision.baseline.model_id == "solo"
        assert decision.baseline.savings_usd == pytest.approx(0.0)
        assert decision.baseline.savings_pct == pytest.approx(0.0)

    def test_baseline_respects_capabilities(self, router: Router) -> None:
        """Comparing against a model that could not have served the request
        would inflate the saving."""
        decision = router.route(
            RequestSpec(prompt=TRIVIAL_PROMPT, effort="high"), "cost_saver"
        )
        baseline_spec = router.registry.get(decision.baseline.model_id)
        assert "effort_control" in baseline_spec.capabilities

    def test_baseline_ignores_policy_budget(self, registry: ModelRegistry) -> None:
        """The baseline is what naive routing would have cost -- and naive
        routing does not respect your budget ceiling."""
        policies = PolicySet.from_dict(
            {
                "policies": {
                    "pinched": {
                        "weights": {"cost": 1},
                        "constraints": {"max_cost_usd": 0.002},
                    }
                }
            }
        )
        decision = Router(registry, policies).route(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert decision.baseline.est_cost_usd > 0.002


class TestExplanation:
    def test_decision_serialises(self, router: Router) -> None:
        payload = router.route(RequestSpec(prompt=HARD_PROMPT)).as_dict()
        assert payload["model_id"]
        assert payload["request"]["signals"]
        assert payload["chosen"]["scores"].keys() == {"cost", "latency", "quality"}
        assert payload["baseline"]["savings_pct"] >= 0
        assert isinstance(payload["runners_up"], list)
        assert isinstance(payload["rejected"], list)

    def test_runners_up_are_ordered_worse_than_the_winner(self, router: Router) -> None:
        decision = router.route(RequestSpec(prompt=HARD_PROMPT))
        totals = [c.total for c in decision.runners_up]
        assert totals == sorted(totals, reverse=True)
        assert all(decision.chosen.total >= total for total in totals)

    def test_every_model_is_accounted_for(self, router: Router) -> None:
        """Chosen + runners-up + rejected must equal the whole registry.

        A model that is silently neither considered nor rejected is invisible,
        and invisible is how a mis-registered model stays broken for months.
        """
        decision = router.route(RequestSpec(prompt=HARD_PROMPT))
        seen = (
            {decision.model_id}
            | {c.model_id for c in decision.runners_up}
            | {r.model_id for r in decision.rejections}
        )
        assert seen == {spec.id for spec in router.registry}

    def test_route_all_policies_covers_every_policy(self, router: Router) -> None:
        results = router.route_all_policies(RequestSpec(prompt=TRIVIAL_PROMPT))
        assert set(results) == set(router.policies.names())
