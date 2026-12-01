"""Multi-objective scoring: turning three incomparable numbers into a choice.

Cost is dollars, latency is milliseconds, quality is a unitless prior. They
cannot be added until they share a scale, so each objective is normalised to
[0, 1] across the *candidate set for this request*, where 1 is best. The
weighted sum of those three is the model's score.

Two consequences worth stating plainly:

1. Scores are relative, not absolute. A 0.82 on one request and a 0.82 on
   another say nothing about each other -- normalisation is per-request by
   design, because "the cheapest option available right now" is the only
   meaningful frame for a choice between the options available right now.

2. Quality is scored as *sufficiency*, not magnitude. This is the load-bearing
   idea of the whole router, and it is explained at _quality_scores().
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from router.features import RequestFeatures
from router.policy import Policy
from router.registry import ModelSpec

# How far below the request's quality bar a model may fall and still be
# considered at all. Within this band it is merely weaker and the sufficiency
# term discounts it smoothly; past it the model is treated as incapable and the
# engine gates it out entirely (see Router._gate).
#
# The hard gate is not redundant with the soft curve, and the value of this
# constant is load-bearing. Measured on the shipped registry: a hard reasoning
# request sets the bar at 0.76, where Haiku scores 0.58. Under cost_saver
# (weights .78/.07/.15) Haiku takes full marks on both cost and latency, so it
# banks 0.85 before quality is even considered -- and beats a Sonnet that can
# actually do the job. At a tolerance of 0.25 the soft curve alone could not
# stop that; at 0.10 the gate removes Haiku outright and Sonnet wins.
#
# So: 0.10 is "a little under the bar, discount it smoothly", and anything
# further under is "cannot plausibly answer this" -- a gate, not a preference,
# because no weighting should be able to trade correctness away.
DEFICIT_TOLERANCE = 0.10

# Of the quality score, how much is "is it good enough" versus "how strong is
# it in absolute terms". The split is what makes quality_first reach for the
# ceiling while cost_saver settles for sufficiency: with headroom at zero
# weight, every adequate model would tie on quality and cost would always
# break the tie, even under a quality-maximising policy.
_HEADROOM_WEIGHT = 0.15


@dataclass(frozen=True)
class Candidate:
    """A model that survived the hard gates, with this request's estimates."""

    spec: ModelSpec
    est_cost_usd: float
    est_latency_ms: float
    quality: float  # this model's quality for the detected task


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    cost_score: float
    latency_score: float
    quality_score: float
    total: float
    sufficient: bool

    @property
    def spec(self) -> ModelSpec:
        return self.candidate.spec

    @property
    def model_id(self) -> str:
        return self.candidate.spec.id

    def as_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "display_name": self.spec.display_name,
            "provider": self.spec.provider,
            "total_score": round(self.total, 4),
            "sufficient": self.sufficient,
            "estimated": {
                "cost_usd": round(self.candidate.est_cost_usd, 8),
                "latency_ms": round(self.candidate.est_latency_ms, 1),
                "quality": round(self.candidate.quality, 4),
            },
            "scores": {
                "cost": round(self.cost_score, 4),
                "latency": round(self.latency_score, 4),
                "quality": round(self.quality_score, 4),
            },
        }


def build_candidate(spec: ModelSpec, features: RequestFeatures) -> Candidate:
    return Candidate(
        spec=spec,
        est_cost_usd=spec.cost_usd(features.est_input_tokens, features.est_output_tokens),
        est_latency_ms=spec.latency_ms(features.est_output_tokens),
        quality=spec.quality_for(features.task),
    )


def _normalise(values: Sequence[float], *, lower_is_better: bool) -> list[float]:
    """Min-max each value onto [0, 1], with 1 always meaning 'best'.

    When every candidate is identical on an objective it carries no information
    for this request, so they all score 1.0 and the objective's weight ends up
    distributed across the others rather than breaking an arbitrary tie.
    """
    if not values:
        return []
    low, high = min(values), max(values)
    span = high - low
    if span <= 0:
        return [1.0] * len(values)
    if lower_is_better:
        return [(high - value) / span for value in values]
    return [(value - low) / span for value in values]


def _quality_scores(
    candidates: Sequence[Candidate], required_quality: float
) -> tuple[list[float], list[bool]]:
    """Score quality as sufficiency against the request's own bar.

    The naive approach -- score quality in proportion to the model's raw
    strength -- makes the strongest model win every quality comparison, so the
    only thing that can ever pull traffic downward is cost. That produces a
    router that is really just a discount coupon: it always wants the flagship
    and only settles when squeezed.

    The economically honest framing is that a request has a quality
    *requirement*, and exceeding it buys you very little. So:

      sufficiency -- 1.0 for any model at or above the bar, falling linearly to
                     0 as it drops a full DEFICIT_TOLERANCE below. Anything
                     past that point never reaches this function: the engine
                     has already gated it out.
      headroom    -- raw strength, normalised across the candidate set. A small
                     term, so it only decides between models that are already
                     sufficient.

    The result: on an easy request every model clears the bar, the sufficiency
    term ties, and cost picks the winner -- which is the saving. On a hard
    request the weak models' sufficiency collapses and no discount can rescue
    them -- which is the safety.
    """
    sufficiency: list[float] = []
    sufficient_flags: list[bool] = []
    for candidate in candidates:
        deficit = required_quality - candidate.quality
        if deficit <= 0:
            sufficiency.append(1.0)
            sufficient_flags.append(True)
        else:
            sufficiency.append(max(0.0, 1.0 - deficit / DEFICIT_TOLERANCE))
            sufficient_flags.append(False)

    headroom = _normalise([c.quality for c in candidates], lower_is_better=False)
    scores = [
        (1.0 - _HEADROOM_WEIGHT) * suff + _HEADROOM_WEIGHT * head
        for suff, head in zip(sufficiency, headroom)
    ]
    return scores, sufficient_flags


def score_candidates(
    candidates: Sequence[Candidate], features: RequestFeatures, policy: Policy
) -> list[ScoredCandidate]:
    """Score and rank candidates best-first.

    Ties are broken by estimated cost, then by model id. Deterministic ordering
    matters more than it sounds: without it, two models that genuinely tie
    would alternate between runs and make the routing table unreproducible.
    """
    if not candidates:
        return []

    cost_scores = _normalise([c.est_cost_usd for c in candidates], lower_is_better=True)
    latency_scores = _normalise(
        [c.est_latency_ms for c in candidates], lower_is_better=True
    )
    quality_scores, sufficient_flags = _quality_scores(
        candidates, features.required_quality
    )

    weights = policy.weights
    scored = [
        ScoredCandidate(
            candidate=candidate,
            cost_score=cost,
            latency_score=latency,
            quality_score=quality,
            total=weights.cost * cost
            + weights.latency * latency
            + weights.quality * quality,
            sufficient=sufficient,
        )
        for candidate, cost, latency, quality, sufficient in zip(
            candidates, cost_scores, latency_scores, quality_scores, sufficient_flags
        )
    ]

    scored.sort(
        key=lambda s: (-s.total, s.candidate.est_cost_usd, s.model_id)
    )
    return scored
