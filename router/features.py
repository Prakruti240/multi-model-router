"""Reading the request: what kind of work is this, and how hard is it?

Everything downstream is a consequence of three numbers produced here:

    task        -- what kind of work (picks the right quality column)
    complexity  -- 0..1, how hard (sets the quality bar the request demands)
    capabilities-- what the model must be able to do at all (a hard gate)

The complexity signal is a transparent heuristic rather than a model call. That
is a deliberate trade: it is free, adds no latency, cannot itself fail, and --
most importantly -- it reports every signal that fired, so a bad route is
debuggable after the fact instead of mysterious. A classifier you cannot
interrogate turns every mis-route into a shrug.

Token counts here are estimates from character length. For real Anthropic
traffic the accurate path is the count_tokens endpoint
(client.messages.count_tokens) -- see estimate_tokens() for where to swap it in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TASKS = ("chat", "code", "reasoning", "extraction", "translation", "creative")

# Roughly 4 characters per token for English prose. Good enough to pick a
# model; not good enough to bill anyone.
_CHARS_PER_TOKEN = 4

# Complexity scoring starts mid-range and is pushed toward either end.
_BASE_SCORE = 0.35
_SIMPLE_CEILING = 0.30
_COMPLEX_FLOOR = 0.60

# The quality bar a request demands, as a function of its complexity. A
# trivial request genuinely does not need a frontier model -- that is the whole
# reason routing saves money -- but nothing should land below 0.45.
_MIN_REQUIRED_QUALITY = 0.45
_MAX_REQUIRED_QUALITY = 0.90

# Expected output length per task, before complexity scaling. Estimating real
# output length matters: assuming every request emits its full max_tokens
# overstates cost by an order of magnitude and pushes every policy toward the
# cheapest model for the wrong reason.
_EXPECTED_OUTPUT_TOKENS = {
    "extraction": 180,
    "translation": 400,
    "chat": 350,
    "code": 800,
    "creative": 900,
    "reasoning": 1000,
}

_WORD_RE = re.compile(r"\b[\w']+\b")

# --- task detection -------------------------------------------------------

_CODE_HINTS = re.compile(
    r"(?:```|\bdef \w+|\bclass \w+|\bfunction \w+|=>|\bimport \b|#include|"
    r"\bselect .+ from \b|\bnpm \b|\bgit \b|traceback|stack ?trace|"
    r"\w+\.(?:py|java|js|ts|tsx|cs|go|rb|rs|sql|sh|yaml|yml|vbs)\b|"
    r"\brefactor\b|\bunit test\b|\bcompile\b|\bstack overflow\b)",
    re.IGNORECASE,
)
_EXTRACTION_HINTS = re.compile(
    r"\b(?:extract|parse|classify|label|categori[sz]e|tag|pull out|"
    r"list all|return (?:only )?(?:the )?json|as json|schema|"
    r"sentiment|redact|normali[sz]e)\b",
    re.IGNORECASE,
)
_TRANSLATION_HINTS = re.compile(
    r"\b(?:translate|translation|in (?:spanish|french|german|japanese|hindi|"
    r"tamil|mandarin|chinese|portuguese|arabic|korean)|"
    r"from english (?:in)?to)\b",
    re.IGNORECASE,
)
_CREATIVE_HINTS = re.compile(
    r"\b(?:write (?:a|an|me a) (?:story|poem|song|script|tagline|slogan|ad|"
    r"blog|essay)|brainstorm|come up with|creative|rewrite .+ tone|"
    r"marketing copy|headline)\b",
    re.IGNORECASE,
)
_REASONING_HINTS = re.compile(
    r"\b(?:analy[sz]e|diagnose|compare|evaluate|design|architect|optimi[sz]e|"
    r"derive|prove|trade[- ]?offs?|root cause|implications?|strategy|"
    r"why (?:does|is|are|did)|best approach|decide (?:between|whether)|"
    r"plan (?:a|the|out)|reason (?:about|through))\b",
    re.IGNORECASE,
)

# --- complexity signals ---------------------------------------------------

_LOOKUP_PHRASING = re.compile(
    r"\b(?:how (?:do|can) i|what(?:'s| is| are)|where (?:is|can|do)|"
    r"who (?:is|do)|when (?:is|do)|can i|do i need)\b",
    re.IGNORECASE,
)
_FAQ_VERBS = re.compile(
    r"\b(?:reset|forgot|change|update|find|locate|download|install|uninstall|"
    r"enable|disable|log ?in|log ?out|sign ?in|cancel|rename|unlock)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"\b(?:could (?:this|it|that) be|would (?:it|this)|is it possible|"
    r"might (?:this|it)|should we|what if)\b",
    re.IGNORECASE,
)
_ERROR_CODE = re.compile(
    r"\b(?:error|err|code|status|exception|exit)\s*[:#-]?\s*\d{2,}\b", re.IGNORECASE
)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{2,}\b")
_VERSION = re.compile(r"\b\d+\.\d+(?:\.\d+)?\b")
_CLAUSE_JOIN = re.compile(
    r"\b(?:and|or|but|whereas|however|also|plus)\b", re.IGNORECASE
)
_STEPWISE = re.compile(
    r"\b(?:step[- ]by[- ]step|first.+then|each of the|for every|"
    r"multi[- ]step|then finally)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RequestSpec:
    """A routing request, independent of any provider's wire format."""

    prompt: str
    system: str | None = None
    task: str | None = None  # caller override; otherwise detected
    max_output_tokens: int = 4096
    expected_output_tokens: int | None = None  # caller override for cost estimates
    has_images: bool = False
    needs_tools: bool = False
    needs_json: bool = False
    needs_thinking: bool = False
    effort: str | None = None  # low|medium|high|xhigh|max
    require_capabilities: frozenset[str] = frozenset()
    # Prompt-compression level: off | safe | aggressive. None defers to
    # OPTIMIZE_PROMPTS. Deliberately ignored by extract() below -- see the
    # note in RequestFeatures.
    optimize: str | None = None

    def text(self) -> str:
        return f"{self.system or ''}\n{self.prompt}".strip()


@dataclass(frozen=True)
class RequestFeatures:
    """What the engine routes on.

    Always derived from the request's *original* text, never a compressed
    version. Compression strips filler, and filler is load-bearing evidence for
    the complexity heuristic: deleting the "and"s that fired `multi_clause`
    would make a hard request score as an easy one and route it to a model that
    cannot answer it. Compression must never be able to make work look easier
    than it is.

    `est_input_tokens` is the one exception -- the runtime overwrites it with
    the compressed count so cost estimates stay accurate. Signals decide
    *which* model; token counts only decide what it will cost.
    """

    task: str
    task_source: str  # "detected" | "caller"
    complexity: float
    required_quality: float
    required_capabilities: frozenset[str]
    est_input_tokens: int
    est_output_tokens: int
    signals: tuple[str, ...] = field(default_factory=tuple)

    def tier(self) -> str:
        """A coarse label for dashboards. The router itself never uses it."""
        if self.complexity <= _SIMPLE_CEILING:
            return "simple"
        if self.complexity >= _COMPLEX_FLOOR:
            return "complex"
        return "medium"


def estimate_tokens(text: str) -> int:
    """Approximate token count from character length.

    TODO(live): for Anthropic traffic, replace with
    client.messages.count_tokens(model=..., messages=..., system=...) and cache
    the result per prompt. That is exact and costs nothing but a round trip;
    this approximation is here so the router runs with no network at all.
    """
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)


def detect_task(text: str) -> str:
    """Classify the kind of work, most-specific pattern first.

    Order matters. Extraction and translation are narrow and unambiguous, so
    they win outright. Code beats reasoning because "analyse this stack trace"
    is a coding request that happens to use a reasoning verb -- the model's
    code column is the one that should decide it.
    """
    if _EXTRACTION_HINTS.search(text):
        return "extraction"
    if _TRANSLATION_HINTS.search(text):
        return "translation"
    if _CODE_HINTS.search(text):
        return "code"
    if _CREATIVE_HINTS.search(text):
        return "creative"
    if _REASONING_HINTS.search(text):
        return "reasoning"
    return "chat"


def score_complexity(text: str) -> tuple[float, list[str]]:
    """Score how hard a request is, and return every signal that fired."""
    words = _WORD_RE.findall(text)
    word_count = len(words)
    score = _BASE_SCORE
    signals: list[str] = []

    def push(delta: float, name: str) -> None:
        nonlocal score
        score += delta
        signals.append(f"{name} ({delta:+.2f})")

    # Harder-tier signals are scored first, because concrete evidence of a
    # technical problem has to be allowed to suppress the cheap-tier signals
    # below. Without that ordering, "how do I fix error 809 after the firmware
    # update?" gets discounted for containing "how do I" and "update" -- FAQ
    # phrasing wrapped around a real diagnosis, routed to the weakest model.
    reasoning_hits = len(_REASONING_HINTS.findall(text))
    if reasoning_hits:
        # Repeated reasoning verbs compound, but only so far: one long sentence
        # should not be able to run the score up on its own.
        push(min(0.13 * reasoning_hits, 0.26), "reasoning_verb")
    if _HYPOTHETICAL.search(text):
        push(0.18, "hypothetical")
    if _STEPWISE.search(text):
        push(0.12, "multi_step")

    technical_evidence = False
    if _ERROR_CODE.search(text):
        push(0.20, "error_code")
        technical_evidence = True
    if _CODE_HINTS.search(text):
        push(0.15, "code_or_log_content")
        technical_evidence = True

    # Acronyms and version numbers are suggestive but not conclusive -- plenty
    # of trivial questions name a system ("how do I reset my VPN password?") --
    # so they nudge the score without earning suppression rights.
    if len(set(_ACRONYM.findall(text))) >= 3:
        push(0.10, "dense_acronyms")
    if _VERSION.search(text):
        push(0.06, "version_identifier")
    if len(_CLAUSE_JOIN.findall(text)) >= 2:
        push(0.08, "multi_clause")
    if text.count("?") >= 2:
        push(0.10, "multiple_questions")
    if word_count > 40:
        push(0.12, "long_request")
    if word_count > 400:
        push(0.10, "very_long_request")

    if technical_evidence:
        signals.append("cheap_signals_suppressed (technical evidence present)")
    else:
        if _LOOKUP_PHRASING.search(text):
            push(-0.15, "lookup_phrasing")
        if _FAQ_VERBS.search(text):
            push(-0.08, "faq_verb")
        if word_count <= 8:
            push(-0.12, "short_request")

    return max(0.0, min(1.0, score)), signals


def required_quality_for(complexity: float) -> float:
    """The quality bar this request demands.

    Linear in complexity between a floor and a ceiling. This is the hinge of
    the whole system: routing only saves money because an easy request gets no
    extra value from a stronger model, and the way that belief enters the
    arithmetic is a *per-request* bar rather than a global one.
    """
    span = _MAX_REQUIRED_QUALITY - _MIN_REQUIRED_QUALITY
    return round(_MIN_REQUIRED_QUALITY + span * complexity, 4)


def _expected_output_tokens(task: str, complexity: float, cap: int) -> int:
    """How many tokens we actually expect back, not the permitted maximum."""
    base = _EXPECTED_OUTPUT_TOKENS.get(task, 400)
    # Harder requests tend to produce longer answers; scale up to ~1.75x.
    scaled = int(base * (0.75 + complexity))
    return max(1, min(scaled, cap))


def extract(request: RequestSpec) -> RequestFeatures:
    """Turn a request into the features the engine routes on."""
    text = request.text()
    complexity, signals = score_complexity(text)

    if request.task:
        task = request.task
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; known: {list(TASKS)}")
        task_source = "caller"
    else:
        task = detect_task(text)
        task_source = "detected"

    est_input = estimate_tokens(text)
    est_output = request.expected_output_tokens or _expected_output_tokens(
        task, complexity, request.max_output_tokens
    )

    capabilities = set(request.require_capabilities)
    if request.has_images:
        capabilities.add("vision")
    if request.needs_tools:
        capabilities.add("tool_use")
    if request.needs_json:
        capabilities.add("json_mode")
    if request.needs_thinking:
        capabilities.add("adaptive_thinking")
    if request.effort:
        # Asking for an effort level is only meaningful on models that accept
        # output_config.effort. Haiku 4.5 errors on it, so this gate keeps
        # effort-controlled traffic away from models that would 400.
        capabilities.add("effort_control")
    if est_input > 200_000:
        capabilities.add("long_context")

    unknown = capabilities - _known_capabilities()
    if unknown:
        raise ValueError(f"unknown required capabilities {sorted(unknown)}")

    return RequestFeatures(
        task=task,
        task_source=task_source,
        complexity=round(complexity, 4),
        required_quality=required_quality_for(complexity),
        required_capabilities=frozenset(capabilities),
        est_input_tokens=est_input,
        est_output_tokens=est_output,
        signals=tuple(signals),
    )


def _known_capabilities() -> frozenset[str]:
    # Imported lazily to keep this module free of a registry dependency at
    # import time; registry.py must stay importable on its own.
    from router.registry import KNOWN_CAPABILITIES

    return KNOWN_CAPABILITIES
