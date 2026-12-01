"""Aggregation, the measured-savings claim, and the bounded record tail."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from router.features import RequestSpec
from router.providers.base import ProviderError
from router.runtime import RouterRuntime
from router.telemetry import Telemetry
from tests.conftest import HARD_PROMPT, TRIVIAL_PROMPT


class TestAggregation:
    def test_counts_and_buckets(self, runtime: RouterRuntime) -> None:
        runtime.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        runtime.route(RequestSpec(prompt=HARD_PROMPT), "quality_first")
        snapshot = runtime.telemetry.snapshot()

        assert snapshot["totals"]["count"] == 2
        assert set(snapshot["by_policy"]) == {"cost_saver", "quality_first"}
        assert set(snapshot["by_tier"]) == {"simple", "complex"}
        assert sum(b["count"] for b in snapshot["by_model"].values()) == 2

    def test_savings_are_measured_against_the_flagship(
        self, runtime: RouterRuntime
    ) -> None:
        for _ in range(5):
            runtime.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        totals = runtime.telemetry.snapshot()["totals"]
        assert totals["baseline_cost_usd"] > totals["est_cost_usd"]
        assert totals["savings_usd"] == pytest.approx(
            totals["baseline_cost_usd"] - totals["est_cost_usd"], abs=1e-9
        )
        assert 0 < totals["savings_pct"] < 100

    def test_zero_state_does_not_divide_by_zero(self) -> None:
        snapshot = Telemetry().snapshot()
        assert snapshot["totals"]["count"] == 0
        assert snapshot["totals"]["savings_pct"] == 0.0
        assert snapshot["totals"]["avg_est_latency_ms"] == 0.0
        assert snapshot["recent"] == []

    def test_estimated_and_actual_are_kept_apart(self, runtime: RouterRuntime) -> None:
        """Collapsing them would hide estimator drift -- which is exactly the
        signal that tells you the router is making bad choices."""
        outcome = asyncio.run(
            runtime.complete(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        )
        record = runtime.telemetry.snapshot()["recent"][0]
        assert record["executed"] is True
        assert record["actual_cost_usd"] is not None
        assert record["est_cost_usd"] is not None

        drift = outcome.as_dict()["estimate_error"]
        assert drift["cost_usd_estimated"] > 0
        assert drift["cost_usd_actual"] > 0
        assert drift["cost_ratio"] is not None

    def test_dry_runs_are_marked_unexecuted(self, runtime: RouterRuntime) -> None:
        runtime.route(RequestSpec(prompt=TRIVIAL_PROMPT))
        record = runtime.telemetry.snapshot()["recent"][0]
        assert record["executed"] is False
        assert record["actual_cost_usd"] is None
        assert runtime.telemetry.snapshot()["totals"]["executed"] == 0


class TestRecords:
    def test_recent_is_newest_first(self, runtime: RouterRuntime) -> None:
        runtime.route(RequestSpec(prompt=TRIVIAL_PROMPT), "cost_saver")
        runtime.route(RequestSpec(prompt=HARD_PROMPT), "quality_first")
        recent = runtime.telemetry.snapshot()["recent"]
        assert recent[0]["policy"] == "quality_first"

    def test_ring_buffer_is_bounded(self) -> None:
        telemetry = Telemetry(max_records=3)
        for _ in range(10):
            telemetry.record(_FakeDecision())  # type: ignore[arg-type]
        snapshot = telemetry.snapshot(recent=100)
        assert len(snapshot["recent"]) == 3
        # Counters keep the full history even though the tail is trimmed.
        assert snapshot["totals"]["count"] == 10

    def test_prompt_preview_is_truncated_and_collapsed(
        self, runtime: RouterRuntime
    ) -> None:
        runtime.route(RequestSpec(prompt="a\n\n  b   " + "x " * 500))
        preview = runtime.telemetry.snapshot()["recent"][0]["prompt_preview"]
        assert len(preview) <= 120
        assert "\n" not in preview

    def test_rejects_zero_capacity(self) -> None:
        with pytest.raises(ValueError, match="must be >= 1"):
            Telemetry(max_records=0)

    def test_reset_clears_everything(self, runtime: RouterRuntime) -> None:
        runtime.route(RequestSpec(prompt=TRIVIAL_PROMPT))
        runtime.telemetry.reset()
        snapshot = runtime.telemetry.snapshot()
        assert snapshot["totals"]["count"] == 0
        assert snapshot["by_model"] == {}


class TestFailuresAreRecorded:
    def test_provider_error_is_counted_not_dropped(
        self, runtime: RouterRuntime
    ) -> None:
        """A failed route still consumed a routing decision.

        Dropping it would make the dashboard's success rate a fiction.
        """

        class Broken:
            name = "broken"

            async def complete(self, **_kwargs):
                raise ProviderError("upstream exploded")

        runtime.providers._cache["mock"] = Broken()  # type: ignore[assignment]
        with pytest.raises(ProviderError):
            asyncio.run(runtime.complete(RequestSpec(prompt=TRIVIAL_PROMPT)))

        snapshot = runtime.telemetry.snapshot()
        assert snapshot["totals"]["count"] == 1
        assert snapshot["totals"]["errors"] == 1
        assert snapshot["recent"][0]["error"] == "upstream exploded"
        assert snapshot["recent"][0]["executed"] is False


def _FakeDecision() -> SimpleNamespace:
    """Minimal stand-in so the ring-buffer test needs no real routing."""
    return SimpleNamespace(
        model_id="m",
        policy=SimpleNamespace(name="p"),
        features=SimpleNamespace(
            task="chat",
            complexity=0.1,
            required_quality=0.5,
            tier=lambda: "simple",
        ),
        spec=SimpleNamespace(provider="mock"),
        chosen=SimpleNamespace(
            candidate=SimpleNamespace(est_cost_usd=1.0, est_latency_ms=10.0)
        ),
        baseline=SimpleNamespace(model_id="b", est_cost_usd=2.0),
    )
