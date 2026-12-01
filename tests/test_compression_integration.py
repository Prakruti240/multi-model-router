"""Compression inside the router: it must cut cost without moving the route."""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from router.features import RequestSpec, extract
from router.runtime import RouterRuntime
from router.service.app import create_app
from router.settings import Settings
from tests.conftest import CONFIG, HARD_PROMPT

# Wordy on purpose, and hard underneath the padding: the filler is what gets
# removed, the reasoning verbs are what must still drive the route.
PADDED_HARD = (
    "I was wondering if you could please kindly help me out here. "
    + HARD_PROMPT
    + " Thanks in advance, and please note it is important to note that the "
    "board needs this prior to the release."
)


@pytest.fixture
def runtime_safe() -> RouterRuntime:
    return RouterRuntime(
        Settings(
            provider_mode="mock",
            models_path=CONFIG / "models.yaml",
            policies_path=CONFIG / "policies.yaml",
            mock_latency_scale=0.0,
            optimize_prompts="safe",
        ).validated()
    )


class TestRoutingIsUnaffected:
    def test_same_model_as_uncompressed(
        self, runtime: RouterRuntime, runtime_safe: RouterRuntime
    ) -> None:
        """The load-bearing guarantee.

        Compression strips the filler that the complexity heuristic partly
        reads. If it fed compressed text to the classifier, a padded hard
        request could score as easy and land on a model that cannot answer it.
        """
        plain = runtime.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        compressed = runtime_safe.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        assert plain.model_id == compressed.model_id
        assert plain.features.complexity == compressed.features.complexity
        assert plain.features.task == compressed.features.task
        assert plain.features.required_quality == compressed.features.required_quality

    def test_signals_come_from_the_original_text(
        self, runtime_safe: RouterRuntime
    ) -> None:
        prepared = runtime_safe.prepare(RequestSpec(prompt=PADDED_HARD))
        assert prepared.prompt_compression.applied
        # Identical to what extraction on the raw prompt produces.
        assert prepared.features.signals == extract(
            RequestSpec(prompt=PADDED_HARD)
        ).signals


class TestEstimatesUseCompressedTokens:
    def test_input_tokens_drop(self, runtime: RouterRuntime, runtime_safe: RouterRuntime) -> None:
        plain = runtime.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        compressed = runtime_safe.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        assert (
            compressed.features.est_input_tokens < plain.features.est_input_tokens
        )

    def test_estimated_cost_drops(
        self, runtime: RouterRuntime, runtime_safe: RouterRuntime
    ) -> None:
        plain = runtime.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        compressed = runtime_safe.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        assert (
            compressed.chosen.candidate.est_cost_usd
            < plain.chosen.candidate.est_cost_usd
        )


class TestTheProviderGetsTheCompressedText:
    def test_prompt_sent_is_compressed(self, runtime_safe: RouterRuntime) -> None:
        sent: dict[str, str] = {}

        class Recording:
            name = "recording"

            async def complete(self, *, spec, prompt, system=None, **_kwargs):
                sent["prompt"] = prompt
                from router.providers.base import CompletionResult

                return CompletionResult(
                    text="ok",
                    model=spec.model_name,
                    input_tokens=len(prompt) // 4,
                    output_tokens=10,
                    latency_ms=1.0,
                    cost_usd=0.0,
                )

        runtime_safe.providers._cache["mock"] = Recording()  # type: ignore[assignment]
        asyncio.run(runtime_safe.complete(RequestSpec(prompt=PADDED_HARD), "cost_saver"))
        assert "Thanks in advance" not in sent["prompt"]
        assert "I was wondering if you could" not in sent["prompt"]
        assert len(sent["prompt"]) < len(PADDED_HARD)

    def test_system_prompt_is_compressed_too(self, runtime_safe: RouterRuntime) -> None:
        prepared = runtime_safe.prepare(
            RequestSpec(
                prompt=PADDED_HARD,
                system=(
                    "You are a helpful assistant. Please kindly respond in order "
                    "to help the user, due to the fact that they are in a hurry."
                ),
            )
        )
        assert prepared.system_compression is not None
        assert prepared.system_compression.applied
        assert "due to the fact that" not in (prepared.system or "")


class TestTelemetry:
    def test_tokens_saved_are_accumulated(self, runtime_safe: RouterRuntime) -> None:
        for _ in range(3):
            runtime_safe.route(RequestSpec(prompt=PADDED_HARD), "cost_saver")
        totals = runtime_safe.telemetry.snapshot()["totals"]
        assert totals["tokens_saved"] > 0

    def test_off_saves_nothing(self, runtime: RouterRuntime) -> None:
        runtime.route(RequestSpec(prompt=PADDED_HARD))
        assert runtime.telemetry.snapshot()["totals"]["tokens_saved"] == 0


class TestRequestLevelOverride:
    def test_request_overrides_the_default(self, runtime: RouterRuntime) -> None:
        """Runtime default is off; the request asks for aggressive."""
        prepared = runtime.prepare(
            RequestSpec(prompt=PADDED_HARD, optimize="aggressive")
        )
        assert prepared.prompt_compression.level == "aggressive"
        assert prepared.saved_tokens > 0

    def test_request_can_disable_it(self, runtime_safe: RouterRuntime) -> None:
        prepared = runtime_safe.prepare(
            RequestSpec(prompt=PADDED_HARD, optimize="off")
        )
        assert prepared.saved_tokens == 0
        assert prepared.prompt == PADDED_HARD

    def test_unknown_level_rejected(self, runtime: RouterRuntime) -> None:
        with pytest.raises(ValueError, match="optimize must be one of"):
            runtime.prepare(RequestSpec(prompt=PADDED_HARD, optimize="max"))


class TestHttpSurface:
    @pytest.fixture
    def client(self, runtime_safe: RouterRuntime) -> TestClient:
        return TestClient(create_app(runtime_safe))

    def test_optimize_endpoint_shows_before_and_after(self, client: TestClient) -> None:
        body = client.post(
            "/optimize", json={"text": PADDED_HARD, "level": "safe"}
        ).json()
        assert body["applied"] is True
        assert body["saved_tokens"] > 0
        assert body["original_text"] == PADDED_HARD
        assert body["optimized_text"] != PADDED_HARD
        assert body["transformations"]

    def test_optimize_rejects_unknown_level(self, client: TestClient) -> None:
        response = client.post("/optimize", json={"text": PADDED_HARD, "level": "x"})
        assert response.status_code == 422

    def test_complete_reports_compression(self, client: TestClient) -> None:
        body = client.post(
            "/complete", json={"prompt": PADDED_HARD, "policy": "cost_saver"}
        ).json()
        assert body["compression"]["prompt"]["applied"] is True
        assert body["compression"]["saved_tokens_total"] > 0

    def test_responses_include_the_rewritten_prompt(self, client: TestClient) -> None:
        """Counts alone are not enough -- you have to be able to read what was
        actually sent, or compression is unauditable."""
        for path in ("/route", "/complete"):
            body = client.post(
                path, json={"prompt": PADDED_HARD, "optimize": "safe"}
            ).json()
            sent = body["compression"]["optimized_prompt"]
            assert sent != PADDED_HARD
            assert "Thanks in advance" not in sent
            assert "trade-offs" in sent, path

    def test_rewritten_prompt_omitted_when_nothing_changed(
        self, client: TestClient
    ) -> None:
        """Echoing an unmodified prompt back on every response is payload bloat."""
        body = client.post(
            "/route", json={"prompt": PADDED_HARD, "optimize": "off"}
        ).json()
        assert "optimized_prompt" not in body["compression"]

    def test_system_prompt_is_returned_when_compressed(
        self, client: TestClient
    ) -> None:
        body = client.post(
            "/route",
            json={
                "prompt": PADDED_HARD,
                "system": (
                    "You are a helpful assistant. Please kindly respond in order "
                    "to help the user, due to the fact that they are in a hurry."
                ),
                "optimize": "safe",
            },
        ).json()
        assert "due to the fact that" not in body["compression"]["optimized_system"]

    def test_route_honours_per_request_level(self, client: TestClient) -> None:
        off = client.post(
            "/route", json={"prompt": PADDED_HARD, "optimize": "off"}
        ).json()
        on = client.post(
            "/route", json={"prompt": PADDED_HARD, "optimize": "aggressive"}
        ).json()
        assert on["request"]["est_input_tokens"] < off["request"]["est_input_tokens"]
        # Same route, cheaper estimate -- the whole point.
        assert on["model_id"] == off["model_id"]

    def test_healthz_reports_the_default_level(self, client: TestClient) -> None:
        assert client.get("/healthz").json()["optimize_prompts"] == "safe"


class TestSettings:
    def test_whitespace_is_stripped(self) -> None:
        """`PROVIDER_MODE= live ` is an easy thing to write in a .env file."""
        settings = Settings(provider_mode=" live ", optimize_prompts=" safe ").validated()
        assert settings.provider_mode == "live"
        assert settings.optimize_prompts == "safe"

    def test_unknown_level_rejected(self) -> None:
        with pytest.raises(ValueError, match="OPTIMIZE_PROMPTS must be one of"):
            Settings(optimize_prompts="maximum").validated()
