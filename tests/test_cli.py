"""The CLI, driven through main() so argument wiring is covered too."""
from __future__ import annotations

import pytest

from router.cli import main
from tests.conftest import CONFIG, HARD_PROMPT, TRIVIAL_PROMPT

BASE = ["--models", str(CONFIG / "models.yaml"), "--policies", str(CONFIG / "policies.yaml")]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVIDER_MODE", "mock")
    monkeypatch.setenv("MOCK_LATENCY_SCALE", "0")


class TestListings:
    def test_models(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([*BASE, "models"]) == 0
        out = capsys.readouterr().out
        assert "opus-5" in out and "haiku-4.5" in out

    def test_policies(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([*BASE, "policies"]) == 0
        out = capsys.readouterr().out
        assert "cost_saver" in out
        assert "(default)" in out


class TestRoute:
    def test_route_prints_the_decision(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([*BASE, "route", TRIVIAL_PROMPT, "--policy", "cost_saver"]) == 0
        out = capsys.readouterr().out
        assert "haiku-4.5" in out
        assert "vs flagship" in out
        assert "signals" in out

    def test_verbose_adds_runners_up_and_rejections(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main([*BASE, "route", HARD_PROMPT, "-v"]) == 0
        out = capsys.readouterr().out
        assert "runners-up:" in out
        assert "gated out:" in out

    def test_json_output_is_parseable(self, capsys: pytest.CaptureFixture[str]) -> None:
        import json

        assert main([*BASE, "route", HARD_PROMPT, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["model_id"]
        assert payload["baseline"]["savings_pct"] >= 0

    def test_output_is_ascii_only(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A stray box-drawing character raises UnicodeEncodeError under the
        legacy Windows code page and takes the whole command down."""
        main([*BASE, "route", HARD_PROMPT, "-v"])
        out = capsys.readouterr().out
        out.encode("cp1252")  # raises if a character cannot be encoded
        assert out.isascii()

    def test_unknown_policy_exits_nonzero(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([*BASE, "route", TRIVIAL_PROMPT, "--policy", "nope"]) == 2
        assert "unknown policy" in capsys.readouterr().err

    def test_no_eligible_model_exits_two_with_reasons(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main([*BASE, "route", TRIVIAL_PROMPT, "--policy", "local_only"]) == 2
        err = capsys.readouterr().err
        assert "no eligible model" in err
        assert "provider_excluded" in err


class TestCompare:
    def test_compare_tabulates_every_policy(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main([*BASE, "compare", HARD_PROMPT]) == 0
        out = capsys.readouterr().out
        for name in ("balanced", "cost_saver", "low_latency", "quality_first", "local_only"):
            assert name in out
        assert "no eligible model" in out  # local_only has nowhere to go
        assert "complexity" in out


class TestComplete:
    def test_complete_calls_the_mock_and_reports_actuals(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main([*BASE, "complete", TRIVIAL_PROMPT, "--policy", "cost_saver"]) == 0
        out = capsys.readouterr().out
        assert "actual" in out
        assert "[mock:haiku-4.5]" in out


class TestConfigErrors:
    def test_bad_registry_exits_two(
        self, tmp_path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        broken = tmp_path / "models.yaml"
        broken.write_text("models: []\n", encoding="utf-8")
        code = main(
            [
                "--models",
                str(broken),
                "--policies",
                str(CONFIG / "policies.yaml"),
                "models",
            ]
        )
        assert code == 2
        assert "configuration error" in capsys.readouterr().err
