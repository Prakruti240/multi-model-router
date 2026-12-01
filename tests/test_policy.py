"""Policy parsing, weight normalisation, and constraint validation."""
from __future__ import annotations

import pytest

from router.policy import Constraints, PolicyError, PolicySet, Weights


def policy_doc(**policies):
    return {"default_policy": next(iter(policies)), "policies": policies}


class TestWeights:
    def test_normalised_to_one(self) -> None:
        weights = Weights.from_dict({"cost": 2, "latency": 1, "quality": 1}, "p")
        assert weights.cost == pytest.approx(0.5)
        assert weights.latency == pytest.approx(0.25)
        assert weights.quality == pytest.approx(0.25)
        assert sum(weights.as_dict().values()) == pytest.approx(1.0)

    def test_ratios_are_what_matter(self) -> None:
        """{cost: 2, quality: 1} and {cost: 0.67, quality: 0.33} must agree."""
        a = Weights.from_dict({"cost": 2, "quality": 1}, "a")
        b = Weights.from_dict({"cost": 0.666667, "quality": 0.333333}, "b")
        assert a.cost == pytest.approx(b.cost, abs=1e-5)

    def test_omitted_objective_is_zero(self) -> None:
        weights = Weights.from_dict({"cost": 1}, "p")
        assert weights.latency == 0.0 and weights.quality == 0.0

    def test_rejects_all_zero(self) -> None:
        with pytest.raises(PolicyError, match="nothing to optimise"):
            Weights.from_dict({"cost": 0, "latency": 0, "quality": 0}, "p")

    def test_rejects_negative(self) -> None:
        with pytest.raises(PolicyError, match="must be >= 0"):
            Weights.from_dict({"cost": -1, "quality": 2}, "p")

    def test_rejects_unknown_objective(self) -> None:
        with pytest.raises(PolicyError, match="unknown weight keys"):
            Weights.from_dict({"cost": 1, "vibes": 1}, "p")


class TestConstraints:
    def test_empty(self) -> None:
        constraints = Constraints.from_dict({}, "p")
        assert constraints.as_dict() == {}
        assert constraints.max_cost_usd is None

    def test_parsed(self) -> None:
        constraints = Constraints.from_dict(
            {
                "max_cost_usd": 0.01,
                "max_latency_ms": 2000,
                "min_quality": 0.8,
                "require": ["vision"],
                "exclude_providers": ["openai"],
            },
            "p",
        )
        assert constraints.max_cost_usd == 0.01
        assert constraints.require == frozenset({"vision"})
        assert constraints.exclude_providers == frozenset({"openai"})
        assert constraints.as_dict()["require"] == ["vision"]

    def test_rejects_unknown_key(self) -> None:
        with pytest.raises(PolicyError, match="unknown constraint keys"):
            Constraints.from_dict({"max_cost": 1}, "p")

    @pytest.mark.parametrize("key", ["max_cost_usd", "max_latency_ms"])
    def test_rejects_non_positive_budget(self, key: str) -> None:
        with pytest.raises(PolicyError, match="must be > 0"):
            Constraints.from_dict({key: 0}, "p")

    def test_rejects_out_of_range_min_quality(self) -> None:
        with pytest.raises(PolicyError, match=r"must be in \[0, 1\]"):
            Constraints.from_dict({"min_quality": 1.5}, "p")


class TestPolicySet:
    def test_shipped_policies_load(self, policies: PolicySet) -> None:
        names = policies.names()
        assert {"balanced", "cost_saver", "low_latency", "quality_first", "local_only"} <= set(names)
        assert policies.default_name == "balanced"

    def test_shipped_policies_are_distinguishable(self, policies: PolicySet) -> None:
        """Two policies with identical weights and constraints are a config bug.

        A duplicated policy looks like a choice but is not one, and it will
        quietly disagree with the name on the tin.
        """
        seen: dict[str, str] = {}
        for policy in policies.all():
            # repr, because constraint values include lists.
            key = repr(
                (
                    sorted(policy.weights.as_dict().items()),
                    sorted(policy.constraints.as_dict().items(), key=str),
                )
            )
            assert key not in seen, f"{policy.name} duplicates {seen.get(key)}"
            seen[key] = policy.name

    def test_quality_first_prefers_cost_over_latency_as_tiebreak(
        self, policies: PolicySet
    ) -> None:
        """Otherwise it pays the fast-mode premium for identical output.

        With latency outweighing cost, a policy that claims to maximise
        quality picks Opus-5-fast over Opus-5 -- same weights, same answer,
        twice the price. That is waste, not quality.
        """
        weights = policies.get("quality_first").weights
        assert weights.cost > weights.latency

    def test_descriptions_are_present(self, policies: PolicySet) -> None:
        assert all(policy.description for policy in policies.all())

    def test_default_lookup(self) -> None:
        policy_set = PolicySet.from_dict(policy_doc(only={"weights": {"cost": 1}}))
        assert policy_set.get().name == "only"
        assert policy_set.get("only").name == "only"

    def test_unknown_policy_lists_options(self, policies: PolicySet) -> None:
        with pytest.raises(PolicyError, match="unknown policy"):
            policies.get("cheapskate")

    def test_rejects_unknown_default(self) -> None:
        with pytest.raises(PolicyError, match="is not defined"):
            PolicySet.from_dict(
                {"default_policy": "nope", "policies": {"a": {"weights": {"cost": 1}}}}
            )

    def test_rejects_missing_weights(self) -> None:
        with pytest.raises(PolicyError, match="missing 'weights'"):
            PolicySet.from_dict(policy_doc(a={"constraints": {}}))

    def test_rejects_missing_policies_key(self) -> None:
        with pytest.raises(PolicyError, match="top-level 'policies' mapping"):
            PolicySet.from_dict({"policy": {}})

    def test_missing_file(self, tmp_path) -> None:
        with pytest.raises(PolicyError, match="not found"):
            PolicySet.load(tmp_path / "absent.yaml")

    def test_default_falls_back_to_first_policy(self) -> None:
        policy_set = PolicySet.from_dict({"policies": {"solo": {"weights": {"cost": 1}}}})
        assert policy_set.default_name == "solo"
