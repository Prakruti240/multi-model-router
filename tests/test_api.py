"""The HTTP surface, exercised through FastAPI's TestClient on mock mode."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from router.runtime import RouterRuntime
from router.service.app import create_app
from tests.conftest import HARD_PROMPT, TRIVIAL_PROMPT


@pytest.fixture
def client(runtime: RouterRuntime) -> TestClient:
    return TestClient(create_app(runtime))


class TestMetadata:
    def test_healthz(self, client: TestClient) -> None:
        body = client.get("/healthz").json()
        assert body["status"] == "ok"
        assert body["provider_mode"] == "mock"
        assert body["models_enabled"] >= 1
        assert "anthropic" in body["providers"]

    def test_models(self, client: TestClient) -> None:
        body = client.get("/models").json()
        assert any(model["id"] == "opus-5" for model in body)
        assert all("capabilities" in model for model in body)

    def test_models_enabled_only(self, client: TestClient) -> None:
        everything = client.get("/models").json()
        enabled = client.get("/models?enabled_only=true").json()
        assert len(enabled) < len(everything)
        assert all(model["enabled"] for model in enabled)

    def test_policies(self, client: TestClient) -> None:
        body = client.get("/policies").json()
        assert body["default"] == "balanced"
        names = {policy["name"] for policy in body["policies"]}
        assert {"cost_saver", "quality_first"} <= names
        for policy in body["policies"]:
            assert sum(policy["weights"].values()) == pytest.approx(1.0)


class TestRoute:
    def test_dry_run_explains_itself(self, client: TestClient) -> None:
        response = client.post("/route", json={"prompt": HARD_PROMPT})
        assert response.status_code == 200
        body = response.json()
        assert body["model_id"]
        assert body["request"]["signals"]
        assert body["runners_up"]
        assert body["baseline"]["model_id"]
        # A dry run must not have called a model.
        assert "completion" not in body

    def test_policy_changes_the_answer(self, client: TestClient) -> None:
        cheap = client.post(
            "/route", json={"prompt": TRIVIAL_PROMPT, "policy": "cost_saver"}
        ).json()
        best = client.post(
            "/route", json={"prompt": HARD_PROMPT, "policy": "quality_first"}
        ).json()
        assert cheap["model_id"] != best["model_id"]
        assert cheap["chosen"]["estimated"]["cost_usd"] < best["chosen"]["estimated"]["cost_usd"]

    def test_compare_covers_every_policy(self, client: TestClient) -> None:
        body = client.post("/route/compare", json={"prompt": HARD_PROMPT}).json()
        assert body["request"]["task"]
        assert body["request"]["complexity"] > 0
        assert {"balanced", "cost_saver", "quality_first", "low_latency", "local_only"} <= set(
            body["by_policy"]
        )

    def test_compare_reports_ineligible_policies_instead_of_failing(
        self, client: TestClient
    ) -> None:
        body = client.post("/route/compare", json={"prompt": TRIVIAL_PROMPT}).json()
        local = body["by_policy"]["local_only"]
        assert local["eligible"] is False
        assert local["rejected"]

    def test_unknown_policy_is_a_400(self, client: TestClient) -> None:
        response = client.post(
            "/route", json={"prompt": TRIVIAL_PROMPT, "policy": "nope"}
        )
        assert response.status_code == 400
        assert response.json()["error"] == "policy_error"

    def test_no_eligible_model_is_a_422_with_reasons(self, client: TestClient) -> None:
        response = client.post(
            "/route", json={"prompt": TRIVIAL_PROMPT, "policy": "local_only"}
        )
        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "no_eligible_model"
        assert body["rejected"]
        assert all({"model_id", "reason"} <= set(item) for item in body["rejected"])

    def test_empty_prompt_is_rejected(self, client: TestClient) -> None:
        assert client.post("/route", json={"prompt": ""}).status_code == 422

    def test_unknown_task_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/route", json={"prompt": TRIVIAL_PROMPT, "task": "telepathy"}
        )
        assert response.status_code == 422

    def test_unknown_effort_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/route", json={"prompt": TRIVIAL_PROMPT, "effort": "ludicrous"}
        )
        assert response.status_code == 422

    def test_capability_flags_are_honoured(self, client: TestClient) -> None:
        body = client.post(
            "/route", json={"prompt": "What is in this image?", "has_images": True}
        ).json()
        assert "vision" in body["request"]["required_capabilities"]


class TestComplete:
    def test_executes_and_reports_drift(self, client: TestClient) -> None:
        body = client.post(
            "/complete", json={"prompt": TRIVIAL_PROMPT, "policy": "cost_saver"}
        ).json()
        assert body["model_id"] == "haiku-4.5"
        assert body["completion"]["text"]
        assert body["completion"]["output_tokens"] > 0
        assert body["estimate_error"]["cost_usd_actual"] > 0

    def test_is_deterministic(self, client: TestClient) -> None:
        payload = {"prompt": TRIVIAL_PROMPT, "policy": "cost_saver"}
        first = client.post("/complete", json=payload).json()
        second = client.post("/complete", json=payload).json()
        assert first["completion"]["text"] == second["completion"]["text"]


class TestStats:
    def test_accumulates(self, client: TestClient) -> None:
        client.post("/route", json={"prompt": TRIVIAL_PROMPT, "policy": "cost_saver"})
        client.post("/complete", json={"prompt": HARD_PROMPT, "policy": "balanced"})
        body = client.get("/stats").json()
        assert body["totals"]["count"] == 2
        assert body["totals"]["executed"] == 1
        assert body["totals"]["savings_pct"] > 0
        assert len(body["recent"]) == 2

    def test_recent_limit(self, client: TestClient) -> None:
        for _ in range(4):
            client.post("/route", json={"prompt": TRIVIAL_PROMPT})
        assert len(client.get("/stats?recent=2").json()["recent"]) == 2

    def test_reset(self, client: TestClient) -> None:
        client.post("/route", json={"prompt": TRIVIAL_PROMPT})
        assert client.delete("/stats").json()["status"] == "reset"
        assert client.get("/stats").json()["totals"]["count"] == 0


class TestDashboard:
    def test_served_at_root(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert "Intelligent Multi-Model Router" in response.text

    def test_dashboard_only_calls_endpoints_that_exist(
        self, client: TestClient
    ) -> None:
        """Cheap guard against the dashboard drifting from the API.

        The page is plain JS with no build step, so a renamed endpoint would
        otherwise only show up as an empty panel in a browser.
        """
        page = client.get("/").text
        for path in ("/healthz", "/policies", "/stats", "/route", "/complete", "/route/compare"):
            assert path in page, f"dashboard no longer references {path}"
        assert client.get("/healthz").status_code == 200
        assert client.get("/policies").status_code == 200
