"""Request analysis: task detection, complexity, and the derived quality bar."""
from __future__ import annotations

import pytest

from router.features import (
    RequestSpec,
    detect_task,
    estimate_tokens,
    extract,
    required_quality_for,
    score_complexity,
)
from tests.conftest import HARD_PROMPT, TRIVIAL_PROMPT


class TestTaskDetection:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Extract the invoice number and total as JSON", "extraction"),
            ("Classify this review's sentiment", "extraction"),
            ("Translate this paragraph into Spanish", "translation"),
            ("def broken(): return 1/0  -- why does this raise?", "code"),
            ("Refactor this module to remove the global state", "code"),
            ("Write me a poem about regression testing", "creative"),
            ("Compare the trade-offs of these two architectures", "reasoning"),
            ("What time does the office open?", "chat"),
        ],
    )
    def test_detection(self, text: str, expected: str) -> None:
        assert detect_task(text) == expected

    def test_code_beats_reasoning(self) -> None:
        """'analyse this stack trace' is a coding request, not a reasoning one.

        The model's code column should decide it, so code must be checked
        before the reasoning verbs that such a request also contains.
        """
        assert detect_task("Analyse this traceback from main.py") == "code"

    def test_caller_override_wins(self) -> None:
        features = extract(RequestSpec(prompt="Hello there", task="reasoning"))
        assert features.task == "reasoning"
        assert features.task_source == "caller"

    def test_detection_is_reported_as_such(self) -> None:
        assert extract(RequestSpec(prompt="Hello there")).task_source == "detected"

    def test_unknown_override_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown task"):
            extract(RequestSpec(prompt="hi", task="telepathy"))


class TestComplexity:
    def test_trivial_scores_low(self) -> None:
        score, _ = score_complexity(TRIVIAL_PROMPT)
        assert score < 0.30

    def test_hard_scores_high(self) -> None:
        score, _ = score_complexity(HARD_PROMPT)
        assert score >= 0.60

    def test_ordering(self) -> None:
        trivial, _ = score_complexity(TRIVIAL_PROMPT)
        medium, _ = score_complexity(
            "Summarise the differences between these two release notes and "
            "tell me which one affects the billing module."
        )
        hard, _ = score_complexity(HARD_PROMPT)
        assert trivial < medium < hard

    def test_technical_evidence_suppresses_cheap_signals(self) -> None:
        """FAQ phrasing wrapped around a real diagnosis must not be discounted.

        "how do I" and "update" are cheap-tier signals; an error code is hard
        evidence of a diagnosis. Without suppression this request would be
        scored as an FAQ lookup and routed to the weakest model.
        """
        score, signals = score_complexity(
            "How do I fix error 809 after the firmware update?"
        )
        assert any("cheap_signals_suppressed" in signal for signal in signals)
        assert not any("lookup_phrasing" in signal for signal in signals)
        assert score > 0.35

    def test_signals_are_reported(self) -> None:
        _, signals = score_complexity(TRIVIAL_PROMPT)
        assert signals, "a routing decision with no explanation is not debuggable"
        assert any("lookup_phrasing" in signal for signal in signals)

    def test_stays_in_unit_range(self) -> None:
        score, _ = score_complexity(
            "analyse diagnose compare evaluate design optimise derive prove "
            "root cause implications why does error 500 ``` v1.2.3 ABC DEF GHI "
            "and or but what if? should we? " * 20
        )
        assert 0.0 <= score <= 1.0

    def test_repeated_reasoning_verbs_are_capped(self) -> None:
        """Compounding is allowed, but bounded.

        Asserted on the reported signal rather than the total score, because
        the total also moves with clause count and length -- which would make
        this test pass for the wrong reason.
        """
        def reasoning_delta(text: str) -> float:
            _, signals = score_complexity(text)
            hit = next(s for s in signals if s.startswith("reasoning_verb"))
            return float(hit.split("(")[1].rstrip(")"))

        assert reasoning_delta("Please analyse the attached quarterly report") == 0.13
        assert reasoning_delta(
            "Please analyse diagnose compare evaluate optimise derive and "
            "prove the attached quarterly report"
        ) == 0.26


class TestRequiredQuality:
    def test_monotonic_in_complexity(self) -> None:
        assert required_quality_for(0.0) < required_quality_for(0.5)
        assert required_quality_for(0.5) < required_quality_for(1.0)

    def test_bounded(self) -> None:
        assert required_quality_for(0.0) == pytest.approx(0.45)
        assert required_quality_for(1.0) == pytest.approx(0.90)

    def test_trivial_request_demands_less_than_hard_one(self) -> None:
        easy = extract(RequestSpec(prompt=TRIVIAL_PROMPT))
        hard = extract(RequestSpec(prompt=HARD_PROMPT))
        assert easy.required_quality < hard.required_quality


class TestCapabilityDerivation:
    def test_flags_become_capabilities(self) -> None:
        features = extract(
            RequestSpec(
                prompt="Describe this chart",
                has_images=True,
                needs_tools=True,
                needs_json=True,
                needs_thinking=True,
            )
        )
        assert features.required_capabilities == frozenset(
            {"vision", "tool_use", "json_mode", "adaptive_thinking"}
        )

    def test_effort_requires_effort_control(self) -> None:
        features = extract(RequestSpec(prompt="Think hard about this", effort="high"))
        assert "effort_control" in features.required_capabilities

    def test_huge_input_requires_long_context(self) -> None:
        # ~250k estimated input tokens, past the 200k window of the smallest
        # model in the registry.
        features = extract(RequestSpec(prompt="x " * 500_000))
        assert features.est_input_tokens > 200_000
        assert "long_context" in features.required_capabilities

    def test_ordinary_input_does_not_require_long_context(self) -> None:
        features = extract(RequestSpec(prompt="x " * 1_000))
        assert "long_context" not in features.required_capabilities

    def test_explicit_requirements_pass_through(self) -> None:
        features = extract(
            RequestSpec(prompt="hi", require_capabilities=frozenset({"streaming"}))
        )
        assert "streaming" in features.required_capabilities

    def test_unknown_requirement_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown required capabilities"):
            extract(RequestSpec(prompt="hi", require_capabilities=frozenset({"magic"})))


class TestTokenEstimates:
    def test_estimate_scales_with_length(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_tokens("a" * 400) == 100

    def test_system_prompt_is_counted(self) -> None:
        without = extract(RequestSpec(prompt="hello"))
        with_system = extract(RequestSpec(prompt="hello", system="x" * 4000))
        assert with_system.est_input_tokens > without.est_input_tokens + 900

    def test_expected_output_is_below_the_cap(self) -> None:
        """Estimating real output length, not the permitted maximum.

        Assuming every request emits its full max_tokens overstates cost by an
        order of magnitude and would push every policy toward the cheapest
        model for the wrong reason.
        """
        features = extract(RequestSpec(prompt=TRIVIAL_PROMPT, max_output_tokens=64_000))
        assert features.est_output_tokens < 2_000

    def test_expected_output_respects_the_cap(self) -> None:
        features = extract(RequestSpec(prompt=HARD_PROMPT, max_output_tokens=64))
        assert features.est_output_tokens <= 64

    def test_caller_override_is_used_verbatim(self) -> None:
        features = extract(
            RequestSpec(prompt=TRIVIAL_PROMPT, expected_output_tokens=4242)
        )
        assert features.est_output_tokens == 4242

    def test_harder_requests_expect_longer_answers(self) -> None:
        easy = extract(RequestSpec(prompt="Hi", task="reasoning"))
        hard = extract(RequestSpec(prompt=HARD_PROMPT, task="reasoning"))
        assert hard.est_output_tokens > easy.est_output_tokens


class TestTier:
    def test_labels(self) -> None:
        assert extract(RequestSpec(prompt=TRIVIAL_PROMPT)).tier() == "simple"
        assert extract(RequestSpec(prompt=HARD_PROMPT)).tier() == "complex"
