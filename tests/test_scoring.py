"""The scoring arithmetic, pinned against a hand-computable registry."""
from __future__ import annotations

import pytest

from router.features import RequestFeatures
from router.policy import PolicySet
from router.registry import ModelRegistry
from router.scoring import (
    DEFICIT_TOLERANCE,
    _normalise,
    build_candidate,
    score_candidates,
)


def features(
    *, complexity: float = 0.5, required_quality: float = 0.6, out: int = 500
) -> RequestFeatures:
    return RequestFeatures(
        task="chat",
        task_source="detected",
        complexity=complexity,
        required_quality=required_quality,
        required_capabilities=frozenset(),
        est_input_tokens=1000,
        est_output_tokens=out,
    )


class TestNormalise:
    def test_lower_is_better_inverts(self) -> None:
        assert _normalise([1.0, 2.0, 3.0], lower_is_better=True) == [1.0, 0.5, 0.0]

    def test_higher_is_better(self) -> None:
        assert _normalise([1.0, 2.0, 3.0], lower_is_better=False) == [0.0, 0.5, 1.0]

    def test_identical_values_all_score_best(self) -> None:
        """An objective that cannot discriminate must not break a tie.

        All-equal means the objective carries no information for this request,
        so every candidate takes full marks and the weight effectively passes
        to the objectives that do discriminate.
        """
        assert _normalise([5.0, 5.0, 5.0], lower_is_better=True) == [1.0, 1.0, 1.0]

    def test_empty(self) -> None:
        assert _normalise([], lower_is_better=True) == []


class TestQualitySufficiency:
    def test_everything_sufficient_lets_cost_decide(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        """The saving: on an easy request, all three clear the bar, so the
        cheapest wins even under an evenly weighted policy."""
        request = features(complexity=0.0, required_quality=0.45)
        candidates = [build_candidate(s, request) for s in tiny_registry]
        scored = score_candidates(candidates, request, tiny_policies.get("even"))
        assert all(candidate.sufficient for candidate in scored)
        assert scored[0].model_id == "cheap"

    def test_insufficient_model_is_flagged(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        request = features(required_quality=0.90)
        candidates = [build_candidate(s, request) for s in tiny_registry]
        scored = {c.model_id: c for c in score_candidates(candidates, request, tiny_policies.get("even"))}
        assert scored["cheap"].sufficient is False
        assert scored["mid"].sufficient is False
        assert scored["strong"].sufficient is True

    def test_deficit_reduces_quality_score_smoothly(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        policy = tiny_policies.get("best")
        scores = []
        # 'cheap' has quality 0.50, so these bars put it at the bar, half a
        # tolerance under, and a full tolerance under.
        for bar in (0.50, 0.55, 0.60):
            request = features(required_quality=bar)
            candidates = [build_candidate(tiny_registry.get("cheap"), request)]
            scores.append(
                score_candidates(candidates, request, policy)[0].quality_score
            )
        assert scores[0] > scores[1] > scores[2]

    def test_at_the_tolerance_edge_sufficiency_is_zero(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        request = features(required_quality=0.50 + DEFICIT_TOLERANCE)
        candidates = [build_candidate(tiny_registry.get("cheap"), request)]
        scored = score_candidates(candidates, request, tiny_policies.get("best"))
        # Single candidate, so the headroom term normalises to its own max.
        assert scored[0].sufficient is False

    def test_headroom_breaks_ties_among_sufficient_models(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        """With quality weighted alone and everyone sufficient, the strongest
        model must still win -- otherwise quality_first could never reach the
        ceiling, because every adequate model would tie."""
        request = features(required_quality=0.45)
        candidates = [build_candidate(s, request) for s in tiny_registry]
        scored = score_candidates(candidates, request, tiny_policies.get("best"))
        assert scored[0].model_id == "strong"


class TestWeightsDoWork:
    def test_each_single_objective_policy_picks_its_own_extreme(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        request = features(required_quality=0.45)
        candidates = [build_candidate(s, request) for s in tiny_registry]
        winners = {
            name: score_candidates(candidates, request, tiny_policies.get(name))[0].model_id
            for name in ("cheapest", "fastest", "best")
        }
        assert winners == {"cheapest": "cheap", "fastest": "cheap", "best": "strong"}

    def test_cost_and_latency_can_disagree(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        """Build a case where the cheap model is not also the fast one.

        In tiny_registry price and speed happen to correlate, so cost and
        latency never disagree and a bug that conflated them would pass. Here
        the cheap model is 50x slower, which forces the two objectives apart.
        """
        registry = ModelRegistry.from_dict(
            {
                "models": [
                    {
                        "id": "slow-cheap",
                        "provider": "mock",
                        "model_name": "a",
                        "price_in_per_mtok": 1.0,
                        "price_out_per_mtok": 1.0,
                        "context_window": 10_000,
                        "max_output_tokens": 5_000,
                        "ttft_ms": 100.0,
                        "output_tokens_per_sec": 10.0,
                        "quality": 0.8,
                    },
                    {
                        "id": "fast-pricey",
                        "provider": "mock",
                        "model_name": "b",
                        "price_in_per_mtok": 50.0,
                        "price_out_per_mtok": 50.0,
                        "context_window": 10_000,
                        "max_output_tokens": 5_000,
                        "ttft_ms": 100.0,
                        "output_tokens_per_sec": 500.0,
                        "quality": 0.8,
                    },
                ]
            }
        )
        request = features(required_quality=0.5)
        candidates = [build_candidate(s, request) for s in registry]
        cheapest = score_candidates(candidates, request, tiny_policies.get("cheapest"))
        fastest = score_candidates(candidates, request, tiny_policies.get("fastest"))
        assert cheapest[0].model_id == "slow-cheap"
        assert fastest[0].model_id == "fast-pricey"


class TestDeterminism:
    def test_identical_models_order_stably(self, tiny_policies: PolicySet) -> None:
        """Two genuinely tied models must not alternate between runs.

        Without a deterministic tiebreak the routing table stops being
        reproducible, and the same request starts producing different answers
        for no visible reason.
        """
        registry = ModelRegistry.from_dict(
            {
                "models": [
                    {
                        "id": f"twin-{suffix}",
                        "provider": "mock",
                        "model_name": "t",
                        "price_in_per_mtok": 1.0,
                        "price_out_per_mtok": 1.0,
                        "context_window": 10_000,
                        "max_output_tokens": 5_000,
                        "ttft_ms": 100.0,
                        "output_tokens_per_sec": 100.0,
                        "quality": 0.8,
                    }
                    for suffix in ("b", "a")
                ]
            }
        )
        request = features(required_quality=0.5)
        candidates = [build_candidate(s, request) for s in registry]
        orders = {
            tuple(
                c.model_id
                for c in score_candidates(candidates, request, tiny_policies.get("even"))
            )
            for _ in range(5)
        }
        assert orders == {("twin-a", "twin-b")}

    def test_empty_candidate_set(self, tiny_policies: PolicySet) -> None:
        assert score_candidates([], features(), tiny_policies.get("even")) == []


class TestCandidateEstimates:
    def test_build_candidate_uses_the_task_column(
        self, registry: ModelRegistry
    ) -> None:
        request = RequestFeatures(
            task="code",
            task_source="detected",
            complexity=0.5,
            required_quality=0.6,
            required_capabilities=frozenset(),
            est_input_tokens=100,
            est_output_tokens=200,
        )
        spec = registry.get("sonnet-5")
        candidate = build_candidate(spec, request)
        assert candidate.quality == spec.quality_by_task["code"]
        assert candidate.est_cost_usd == pytest.approx(spec.cost_usd(100, 200))
        assert candidate.est_latency_ms == pytest.approx(spec.latency_ms(200))

    def test_serialisation_is_json_friendly(
        self, tiny_registry: ModelRegistry, tiny_policies: PolicySet
    ) -> None:
        request = features()
        candidates = [build_candidate(s, request) for s in tiny_registry]
        payload = score_candidates(candidates, request, tiny_policies.get("even"))[0].as_dict()
        assert set(payload) == {
            "model_id",
            "display_name",
            "provider",
            "total_score",
            "sufficient",
            "estimated",
            "scores",
        }
