"""Prompt compression: say the same thing in fewer tokens.

This compounds with routing rather than overlapping it. Routing picks a cheaper
*rate*; compression reduces the *quantity* billed at that rate. Both savings
multiply.

Two rules shape the whole design:

1. **Never touch content where exact bytes matter.** Code, URLs and file paths
   are extracted into placeholders before any rewriting and restored afterwards.
   A compressor that helpfully deletes "the" from inside a regex has destroyed
   the request to save four tokens.

2. **Never claim a saving it did not make.** Every rewrite is counted, the
   before/after token counts are reported, and if the result is not actually
   shorter the original is returned untouched with a stated reason. Compression
   that silently makes a prompt longer is worse than no compression.

It is deliberately *lexical*, not semantic: no model call, no network, fully
deterministic, so it adds no latency and cannot itself fail. The flip side is
the honest limit -- it removes provably redundant wording, not redundant
*ideas*. It cannot tell you paragraph three repeats paragraph one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Iterable

from router.features import estimate_tokens

LEVELS = ("off", "safe", "aggressive")

# Below this many characters, rewriting risks more than it saves -- the token
# estimate is too coarse for the result to mean anything.
_MIN_LENGTH = 40

# If protected spans dominate the text it is a code paste, not prose, and there
# is nothing here worth compressing.
_MOSTLY_CODE_RATIO = 0.6

# Spans whose exact bytes must survive. Order matters: fenced blocks are
# matched before inline code so a fence is not shredded into inline spans.
_PROTECTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"```[\s\S]*?```"),            # fenced code block
    re.compile(r"~~~[\s\S]*?~~~"),            # alternative fence
    re.compile(r"`[^`\n]+`"),                 # inline code
    re.compile(r"https?://\S+"),              # URL
    re.compile(r"[A-Za-z]:\\[^\s,;]+"),       # Windows path
    re.compile(r"(?<![\w/])/(?:[\w.-]+/)+[\w.-]+"),  # POSIX path
    re.compile(r"\b[\w.-]+\.(?:py|java|js|ts|tsx|cs|go|rb|rs|sql|sh|ya?ml|json|xml|csv|log|txt|md)\b"),
)

_PLACEHOLDER = "\x00{}\x00"
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")


@dataclass(frozen=True)
class CompressionResult:
    text: str
    original_tokens: int
    optimized_tokens: int
    level: str
    transformations: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    skipped_reason: str | None = None

    @property
    def saved_tokens(self) -> int:
        return max(0, self.original_tokens - self.optimized_tokens)

    @property
    def reduction_pct(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return round(self.saved_tokens / self.original_tokens * 100.0, 2)

    @property
    def applied(self) -> bool:
        return self.skipped_reason is None and self.saved_tokens > 0

    def as_dict(self) -> dict[str, object]:
        return {
            "level": self.level,
            "applied": self.applied,
            "original_tokens": self.original_tokens,
            "optimized_tokens": self.optimized_tokens,
            "saved_tokens": self.saved_tokens,
            "reduction_pct": self.reduction_pct,
            "transformations": [
                {"rule": rule, "count": count} for rule, count in self.transformations
            ],
            "skipped_reason": self.skipped_reason,
        }


# --- rewrite rules --------------------------------------------------------
#
# (name, pattern, replacement). Patterns are applied in order; each one's hit
# count is reported so a surprising rewrite is traceable to the rule that did
# it rather than to "the compressor".

def _phrase(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# Verbose constructions with exact shorter equivalents. These are the safest
# wins available: same meaning, strictly fewer tokens.
_WORDY_PHRASES: tuple[tuple[str, str], ...] = (
    (r"\bdue to the fact that\b", "because"),
    (r"\b(?:despite|in spite of) the fact that\b", "although"),
    (r"\bin the event that\b", "if"),
    (r"\bin order to\b", "to"),
    (r"\bfor the purpose of\b", "for"),
    (r"\bwith (?:regard|respect|reference) to\b", "about"),
    (r"\bin relation to\b", "about"),
    (r"\bat (?:this point in time|the present time)\b", "now"),
    (r"\bin the near future\b", "soon"),
    (r"\bon a regular basis\b", "regularly"),
    (r"\bprior to\b", "before"),
    (r"\bsubsequent to\b", "after"),
    (r"\ba large number of\b", "many"),
    (r"\ba (?:majority|number) of\b", "most"),
    (r"\b(?:has|have) the ability to\b", "can"),
    (r"\b(?:is|are) able to\b", "can"),
    (r"\btake into consideration\b", "consider"),
    (r"\bmake a decision\b", "decide"),
    (r"\bprovide an explanation (?:of|for)\b", "explain"),
    (r"\bconduct an analysis of\b", "analyse"),
    (r"\bin the absence of\b", "without"),
    (r"\bby means of\b", "by"),
    (r"\bas a consequence of\b", "because of"),
)

# Phrases that carry no instruction at all -- deleting them changes nothing
# about what is being asked.
_FILLER_PHRASES: tuple[str, ...] = (
    r"\bi was wondering if you could\b",
    r"\b(?:can|could|would) you please\b",
    r"\bif you (?:could|would|don't mind)\b",
    r"\bi (?:would like|want) you to\b",
    r"\bplease (?:be so kind as to|kindly)\b",
    r"\bthanks? (?:you )?in advance\b",
    r"\bit is important to note that\b",
    r"\bit should be noted that\b",
    r"\bas (?:you (?:may|might) know|a matter of fact)\b",
    r"\bneedless to say\b",
    r"\bthe fact of the matter is(?: that)?\b",
    r"\bi (?:think|believe|feel) that\b",
    r"\bit (?:seems|appears) that\b",
    r"\bin my (?:humble )?opinion\b",
    r"\bfor what it'?s worth\b",
    r"\bat the end of the day\b",
    r"\bplease\b",
    r"\bkindly\b",
)

# Hedges and intensifiers. Dropping them shifts nuance, so they are aggressive
# only -- "very urgent" and "urgent" are not the same instruction.
_AGGRESSIVE_FILLERS: tuple[str, ...] = (
    r"\b(?:basically|essentially|actually|literally|simply|really|quite|"
    r"rather|somewhat|fairly|very|extremely|just|definitely|certainly|"
    r"obviously|clearly)\b",
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _protect(text: str) -> tuple[str, list[str]]:
    """Swap spans whose bytes matter for opaque placeholders."""
    stored: list[str] = []

    def store(match: re.Match[str]) -> str:
        stored.append(match.group(0))
        return _PLACEHOLDER.format(len(stored) - 1)

    for pattern in _PROTECTED_PATTERNS:
        text = pattern.sub(store, text)
    return text, stored


def _restore(text: str, stored: list[str]) -> str:
    def put_back(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return stored[index] if index < len(stored) else match.group(0)

    return _PLACEHOLDER_RE.sub(put_back, text)


def _tidy(text: str) -> str:
    """Repair the debris that deletions leave behind.

    Removing a phrase mid-sentence strands double spaces, orphaned commas and
    lowercase sentence openings. Left alone these look like corruption, and a
    prompt that looks corrupted gets the model's attention for the wrong
    reason.
    """
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:])\s*([,.;:])", r"\2", text)
    # Deleting a trailing sentence ("... release. Thanks in advance.") strands
    # its full stop next to the previous one. Collapse the pair, but leave a
    # genuine ellipsis alone.
    text = re.sub(r"(?<!\.)([.!?])\s*\.(?!\.)", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip *before* re-capitalising: removing a leading "Please " leaves the
    # sentence starting with a space, and `^` then no longer sits against the
    # letter that needs raising.
    text = text.strip()

    # The lookahead keeps identifiers out of it -- `alm_client`, `v2` and
    # `camelCase` are not sentences that lost their capital letter, and
    # "Alm_client" would be a new bug introduced in the name of tidiness.
    text = re.sub(
        r"(^|[.!?]\s+)([a-z])(?=[a-z]*\b)",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )
    return text


def _dedupe_sentences(text: str) -> tuple[str, int]:
    """Drop verbatim repeated sentences, keeping the first occurrence."""
    sentences = _SENTENCE_SPLIT.split(text)
    if len(sentences) < 2:
        return text, 0
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for sentence in sentences:
        key = re.sub(r"\W+", " ", sentence).strip().lower()
        if key and key in seen:
            removed += 1
            continue
        if key:
            seen.add(key)
        kept.append(sentence)
    return (" ".join(kept), removed) if removed else (text, 0)


def _apply(
    text: str, rules: Iterable[tuple[str, re.Pattern[str], str]]
) -> tuple[str, list[tuple[str, int]]]:
    hits: list[tuple[str, int]] = []
    for name, pattern, replacement in rules:
        text, count = pattern.subn(replacement, text)
        if count:
            hits.append((name, count))
    return text, hits


def compress(text: str, level: str = "safe") -> CompressionResult:
    """Rewrite `text` to use fewer tokens without changing what it asks for."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {list(LEVELS)}, got {level!r}")

    original_tokens = estimate_tokens(text)
    unchanged = CompressionResult(
        text=text,
        original_tokens=original_tokens,
        optimized_tokens=original_tokens,
        level=level,
    )

    if level == "off":
        return replace(unchanged, skipped_reason="level_off")
    if len(text.strip()) < _MIN_LENGTH:
        return replace(unchanged, skipped_reason="too_short")

    protected, stored = _protect(text)
    protected_chars = sum(len(span) for span in stored)
    if text and protected_chars / len(text) > _MOSTLY_CODE_RATIO:
        return replace(unchanged, skipped_reason="mostly_code_or_urls")

    rules: list[tuple[str, re.Pattern[str], str]] = [
        ("collapse_whitespace", re.compile(r"[ \t]{2,}"), " "),
        ("redundant_punctuation", re.compile(r"([!?])\1{1,}"), r"\1"),
    ]
    rules += [
        (f"wordy:{replacement}", _phrase(pattern), replacement)
        for pattern, replacement in _WORDY_PHRASES
    ]
    rules += [("filler_phrase", _phrase(pattern), "") for pattern in _FILLER_PHRASES]

    if level == "aggressive":
        rules += [
            ("intensifier", _phrase(pattern), "") for pattern in _AGGRESSIVE_FILLERS
        ]
        # Articles are pure grammar: a model reads "summarise the report" and
        # "summarise report" identically. Lossy for a human reader, which is
        # exactly why it is not in the safe tier.
        rules.append(("article", re.compile(r"\b(?:a|an|the)\s+", re.IGNORECASE), ""))

    working, hits = _apply(protected, rules)
    working, deduped = _dedupe_sentences(working)
    if deduped:
        hits.append(("duplicate_sentence", deduped))

    working = _tidy(working)
    result_text = _restore(working, stored)
    optimized_tokens = estimate_tokens(result_text)

    # The guard that keeps this honest: if the rewrite did not actually shrink
    # the prompt, throw it away. A compressor is allowed to do nothing; it is
    # not allowed to make things worse while reporting a saving.
    if optimized_tokens >= original_tokens:
        return replace(unchanged, skipped_reason="no_token_gain")

    return CompressionResult(
        text=result_text,
        original_tokens=original_tokens,
        optimized_tokens=optimized_tokens,
        level=level,
        transformations=tuple(hits),
    )
