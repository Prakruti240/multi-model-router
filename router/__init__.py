"""Intelligent multi-model routing for LLM workloads.

Pick the cheapest model that is actually good enough for the request in front
of you, under an explicit policy, and be able to explain the choice afterwards.
"""
from __future__ import annotations

__version__ = "0.1.0"

from router.compression import CompressionResult, compress
from router.engine import NoEligibleModel, Rejection, Router, RoutingDecision
from router.features import RequestFeatures, RequestSpec
from router.policy import Policy, PolicySet, Weights
from router.registry import ModelRegistry, ModelSpec, RegistryError
from router.runtime import CompletionOutcome, PreparedRequest, RouterRuntime
from router.scoring import Candidate, ScoredCandidate
from router.telemetry import Telemetry

__all__ = [
    "__version__",
    "Candidate",
    "CompletionOutcome",
    "CompressionResult",
    "ModelRegistry",
    "ModelSpec",
    "NoEligibleModel",
    "Policy",
    "PolicySet",
    "PreparedRequest",
    "Rejection",
    "RegistryError",
    "RequestFeatures",
    "RequestSpec",
    "Router",
    "RouterRuntime",
    "RoutingDecision",
    "ScoredCandidate",
    "Telemetry",
    "Weights",
    "compress",
]
