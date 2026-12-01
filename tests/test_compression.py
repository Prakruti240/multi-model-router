"""Prompt compression: it must shrink prose, and never corrupt code."""
from __future__ import annotations

import pytest

from router.compression import LEVELS, compress

WORDY = (
    "I was wondering if you could please kindly provide an explanation of why "
    "the deployment failed, due to the fact that the team needs to make a "
    "decision prior to the release. Thanks in advance."
)


class TestItActuallyCompresses:
    def test_wordy_prose_shrinks(self) -> None:
        result = compress(WORDY, "safe")
        assert result.applied
        assert result.optimized_tokens < result.original_tokens
        assert result.reduction_pct > 10

    def test_aggressive_beats_safe(self) -> None:
        safe = compress(WORDY, "safe")
        aggressive = compress(WORDY, "aggressive")
        assert aggressive.optimized_tokens <= safe.optimized_tokens

    def test_meaning_bearing_words_survive(self) -> None:
        """Filler goes; the actual request does not.

        Note "decide" rather than "decision" -- `make a decision` is rewritten
        to `decide`, which is the substitution working, not content loss.
        """
        result = compress(WORDY, "safe")
        lowered = result.text.lower()
        for word in ("deployment", "failed", "team", "decide", "release"):
            assert word in lowered, result.text

    def test_no_doubled_terminal_punctuation(self) -> None:
        """Removing a trailing sentence must not strand its full stop."""
        result = compress(WORDY, "safe")
        assert ".." not in result.text
        assert not result.text.endswith("..")

    def test_wordy_phrases_are_substituted(self) -> None:
        result = compress(
            "We delayed the release due to the fact that in order to ship we "
            "must take into consideration the audit prior to sign-off.",
            "safe",
        )
        assert "due to the fact that" not in result.text
        assert "because" in result.text
        assert "consider" in result.text
        assert "before" in result.text

    def test_duplicate_sentences_are_dropped(self) -> None:
        text = (
            "The build is broken on main. Someone should look at it today. "
            "The build is broken on main."
        )
        result = compress(text, "safe")
        assert ("duplicate_sentence", 1) in result.transformations
        assert result.text.lower().count("the build is broken on main") == 1

    def test_articles_only_dropped_when_aggressive(self) -> None:
        text = "Summarise the quarterly report and send the summary to the board."
        assert " the " in compress(text, "safe").text
        assert " the " not in compress(text, "aggressive").text

    def test_intensifiers_only_dropped_when_aggressive(self) -> None:
        text = "This is a very urgent and really important production incident."
        assert "very" in compress(text, "safe").text
        assert "very" not in compress(text, "aggressive").text


class TestItNeverCorruptsCode:
    def test_fenced_code_is_byte_identical(self) -> None:
        """A compressor that deletes 'the' from inside a regex has destroyed
        the request to save four tokens."""
        block = '```python\nif the_flag and the_other:\n    return "the value"\n```'
        text = f"Please kindly explain in order to help me understand:\n{block}\nThanks in advance."
        result = compress(text, "aggressive")
        assert block in result.text

    def test_inline_code_is_preserved(self) -> None:
        text = "Please explain what `the_config.get('a')` does, due to the fact that it fails."
        result = compress(text, "aggressive")
        assert "`the_config.get('a')`" in result.text

    def test_urls_are_preserved(self) -> None:
        url = "https://example.com/the/path?a=the&b=an"
        text = f"Please kindly fetch {url} in order to check the status of the job."
        result = compress(text, "aggressive")
        assert url in result.text

    def test_windows_paths_are_preserved(self) -> None:
        path = r"C:\Users\2407421\AI agents\llm-router\router\engine.py"
        text = f"Please kindly review {path} due to the fact that the gate is wrong."
        result = compress(text, "aggressive")
        assert path in result.text

    def test_filenames_are_preserved(self) -> None:
        text = "Please kindly check the_module.py in order to find the bug."
        result = compress(text, "aggressive")
        assert "the_module.py" in result.text

    def test_mostly_code_is_skipped(self) -> None:
        text = "Explain:\n```\n" + "x = the_value + an_offset\n" * 40 + "```"
        result = compress(text, "aggressive")
        assert not result.applied
        assert result.skipped_reason == "mostly_code_or_urls"
        assert result.text == text


class TestItNeverLies:
    def test_no_gain_returns_the_original_untouched(self) -> None:
        """A compressor may do nothing. It may not make things worse while
        reporting a saving."""
        text = "Deploy build 42 to staging now and confirm the health check passes."
        result = compress(text, "safe")
        if not result.applied:
            assert result.text == text
            assert result.saved_tokens == 0
            assert result.skipped_reason in ("no_token_gain", "too_short")

    def test_output_is_never_longer(self) -> None:
        for text in (
            WORDY,
            "Short one.",
            "Analyse the trade-offs and derive a recommendation for the board.",
            "```code```",
            "a " * 500,
        ):
            for level in LEVELS:
                result = compress(text, level)
                assert result.optimized_tokens <= result.original_tokens, (level, text)

    def test_level_off_is_a_no_op(self) -> None:
        result = compress(WORDY, "off")
        assert result.text == WORDY
        assert result.saved_tokens == 0
        assert result.skipped_reason == "level_off"

    def test_short_text_is_skipped(self) -> None:
        result = compress("Please help", "safe")
        assert result.skipped_reason == "too_short"
        assert result.text == "Please help"

    def test_every_rewrite_is_attributed(self) -> None:
        """A surprising rewrite must be traceable to the rule that did it."""
        result = compress(WORDY, "safe")
        assert result.transformations
        for rule, count in result.transformations:
            assert isinstance(rule, str) and rule
            assert count >= 1

    def test_reduction_pct_matches_the_token_counts(self) -> None:
        result = compress(WORDY, "aggressive")
        expected = result.saved_tokens / result.original_tokens * 100
        assert result.reduction_pct == pytest.approx(expected, abs=0.01)

    def test_unknown_level_rejected(self) -> None:
        with pytest.raises(ValueError, match="level must be one of"):
            compress(WORDY, "maximum")

    def test_serialises(self) -> None:
        payload = compress(WORDY, "safe").as_dict()
        assert set(payload) == {
            "level",
            "applied",
            "original_tokens",
            "optimized_tokens",
            "saved_tokens",
            "reduction_pct",
            "transformations",
            "skipped_reason",
        }


class TestOutputIsStillReadable:
    def test_no_stranded_punctuation(self) -> None:
        result = compress(WORDY, "safe")
        assert " ," not in result.text
        assert " ." not in result.text
        assert ",," not in result.text
        assert "  " not in result.text

    def test_sentences_stay_capitalised(self) -> None:
        """Deleting a leading 'Please' must not leave a lowercase sentence."""
        result = compress(
            "Please analyse the failure report. Please summarise the root cause "
            "for the board in order to close the incident.",
            "safe",
        )
        for sentence in result.text.split(". "):
            if sentence.strip():
                assert sentence.strip()[0].isupper(), result.text

    def test_identifiers_are_not_sentence_capitalised(self) -> None:
        """'Alm_client' would be a new bug introduced in the name of tidiness."""
        result = compress(
            "Please check alm_client for the retry bug. Please also check "
            "camelCase naming in order to keep it consistent.",
            "safe",
        )
        assert "alm_client" in result.text
        assert "Alm_client" not in result.text
        assert "camelCase" in result.text
