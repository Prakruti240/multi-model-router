"""The registry is load-bearing data, so its validation is tested as code."""
from __future__ import annotations

import pytest

from router.registry import ModelRegistry, RegistryError


def _model(**overrides):
    base = {
        "id": "m1",
        "provider": "mock",
        "model_name": "m1",
        "price_in_per_mtok": 1.0,
        "price_out_per_mtok": 2.0,
        "context_window": 1000,
        "max_output_tokens": 500,
        "ttft_ms": 100.0,
        "output_tokens_per_sec": 50.0,
        "quality": 0.5,
    }
    base.update(overrides)
    return {"models": [base]}


class TestShippedRegistry:
    def test_real_config_loads(self, registry: ModelRegistry) -> None:
        assert len(registry) >= 4
        assert {"anthropic", "ollama", "openai"} <= registry.providers()

    def test_enabled_is_a_subset(self, registry: ModelRegistry) -> None:
        enabled = registry.enabled()
        assert 0 < len(enabled) <= len(registry)
        assert all(spec.enabled for spec in enabled)

    def test_unpriced_models_ship_disabled(self, registry: ModelRegistry) -> None:
        """A zero price on a paid provider would silently win every cost race.

        The OpenAI rows are placeholders; if someone enables one without
        filling in the rate card, the cost objective starts optimising against
        a model that appears free. Catch it here rather than in a bill.
        """
        for spec in registry.enabled():
            if spec.provider in ("anthropic", "openai"):
                assert spec.price_in_per_mtok > 0, f"{spec.id} is enabled but unpriced"
                assert spec.price_out_per_mtok > 0, f"{spec.id} is enabled but unpriced"

    def test_anthropic_pricing_matches_published_rates(
        self, registry: ModelRegistry
    ) -> None:
        expected = {
            "haiku-4.5": (1.00, 5.00, 200_000),
            "sonnet-5": (2.00, 10.00, 1_000_000),
            "opus-5": (5.00, 25.00, 1_000_000),
            "fable-5": (10.00, 50.00, 1_000_000),
        }
        for model_id, (price_in, price_out, context) in expected.items():
            spec = registry.get(model_id)
            assert spec.price_in_per_mtok == price_in
            assert spec.price_out_per_mtok == price_out
            assert spec.context_window == context

    def test_haiku_does_not_claim_effort_control(self, registry: ModelRegistry) -> None:
        """output_config.effort errors on Haiku 4.5, so it must not advertise it.

        This is the capability gate doing real work: an effort-bearing request
        routed here would 400 at the provider.
        """
        assert "effort_control" not in registry.get("haiku-4.5").capabilities
        assert "effort_control" in registry.get("sonnet-5").capabilities


class TestArithmetic:
    def test_cost(self, tiny_registry: ModelRegistry) -> None:
        # 1_000_000 in + 1_000_000 out at $10/$10 per MTok = $20.
        assert tiny_registry.get("mid").cost_usd(1_000_000, 1_000_000) == 20.0

    def test_cost_scales_down(self, tiny_registry: ModelRegistry) -> None:
        assert tiny_registry.get("cheap").cost_usd(1_000, 1_000) == pytest.approx(0.002)

    def test_latency_is_ttft_plus_generation(self, tiny_registry: ModelRegistry) -> None:
        # 200ms to first token, then 500 tokens at 50/s = 10s.
        assert tiny_registry.get("mid").latency_ms(500) == pytest.approx(10_200.0)

    def test_quality_falls_back_to_general(self, registry: ModelRegistry) -> None:
        spec = registry.get("sonnet-5")
        assert spec.quality_for("code") == spec.quality_by_task["code"]
        # No override for a task means the general score, not an error.
        assert spec.quality_for("unmapped-task") == spec.quality

    def test_capability_helpers(self, tiny_registry: ModelRegistry) -> None:
        spec = tiny_registry.get("mid")
        assert spec.supports(frozenset({"vision"}))
        assert not spec.supports(frozenset({"tool_use"}))
        assert spec.missing(frozenset({"vision", "tool_use"})) == frozenset({"tool_use"})


class TestValidation:
    def test_rejects_unknown_capability(self) -> None:
        with pytest.raises(RegistryError, match="unknown capabilities"):
            ModelRegistry.from_dict(_model(capabilities=["visoin"]))

    def test_rejects_unknown_task_label(self) -> None:
        with pytest.raises(RegistryError, match="unknown task labels"):
            ModelRegistry.from_dict(_model(quality_by_task={"coding": 0.9}))

    def test_rejects_quality_out_of_range(self) -> None:
        with pytest.raises(RegistryError, match=r"must be in \[0, 1\]"):
            ModelRegistry.from_dict(_model(quality=1.4))

    def test_rejects_out_of_range_task_quality(self) -> None:
        with pytest.raises(RegistryError, match=r"must be in \[0, 1\]"):
            ModelRegistry.from_dict(_model(quality_by_task={"code": -0.1}))

    def test_rejects_negative_price(self) -> None:
        with pytest.raises(RegistryError, match="must be >= 0"):
            ModelRegistry.from_dict(_model(price_in_per_mtok=-1))

    def test_rejects_zero_throughput(self) -> None:
        with pytest.raises(RegistryError, match="must be > 0"):
            ModelRegistry.from_dict(_model(output_tokens_per_sec=0))

    def test_rejects_output_cap_above_context_window(self) -> None:
        with pytest.raises(RegistryError, match="exceeds context_window"):
            ModelRegistry.from_dict(_model(max_output_tokens=5000, context_window=1000))

    def test_rejects_missing_field(self) -> None:
        raw = _model()
        del raw["models"][0]["price_out_per_mtok"]
        with pytest.raises(RegistryError, match="missing required field"):
            ModelRegistry.from_dict(raw)

    def test_rejects_missing_id(self) -> None:
        raw = _model()
        raw["models"][0]["id"] = ""
        with pytest.raises(RegistryError, match="non-empty 'id'"):
            ModelRegistry.from_dict(raw)

    def test_rejects_duplicate_ids(self) -> None:
        raw = _model()
        raw["models"].append(dict(raw["models"][0]))
        with pytest.raises(RegistryError, match="duplicate model id"):
            ModelRegistry.from_dict(raw)

    def test_rejects_empty_registry(self) -> None:
        with pytest.raises(RegistryError, match="registry is empty"):
            ModelRegistry.from_dict({"models": []})

    def test_rejects_missing_models_key(self) -> None:
        with pytest.raises(RegistryError, match="top-level 'models' list"):
            ModelRegistry.from_dict({"modles": []})

    def test_unknown_id_lookup_lists_options(self, tiny_registry: ModelRegistry) -> None:
        with pytest.raises(RegistryError, match="unknown model id"):
            tiny_registry.get("nope")

    def test_missing_file(self, tmp_path) -> None:
        with pytest.raises(RegistryError, match="not found"):
            ModelRegistry.load(tmp_path / "absent.yaml")
