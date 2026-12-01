"""Shared fixtures.

Two kinds of fixture on purpose:

  * `runtime` / `registry` load the *real* config/ files. Tests built on these
    are also tests of the shipped rate card and policies -- if someone reprices
    a model badly enough to invert a routing decision, the suite notices.
  * `tiny_*` build a minimal in-memory registry. Tests built on these pin the
    scoring arithmetic, and must not move when the real registry is edited.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from router.policy import PolicySet
from router.registry import ModelRegistry
from router.runtime import RouterRuntime
from router.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = PROJECT_ROOT / "config"

# Prompts used across several test modules. Chosen to sit at clearly different
# points on the complexity scale rather than near a boundary, so the tests
# assert on routing behaviour and not on heuristic tuning.
TRIVIAL_PROMPT = "What is the capital of France?"

# Deliberately free of code markers (no filenames, no stack traces): those
# would make this a `code` request, and the tests below reason about the
# `reasoning` quality column. Measured: complexity 0.69, bar 0.76.
HARD_PROMPT = (
    "Analyse the trade-offs between patching our regression suite's locators "
    "and rewriting them, evaluate the risk each option carries for the next "
    "release, and derive a recommendation we can defend to the release board."
)

# A hard request that *is* about code, for the task-detection paths.
CODE_PROMPT = (
    "Analyse why alm_client.py raises error 809 after the 12.5 upgrade and "
    "refactor the retry loop so it stops swallowing the stack trace."
)


@pytest.fixture(scope="session")
def registry() -> ModelRegistry:
    return ModelRegistry.load(CONFIG / "models.yaml")


@pytest.fixture(scope="session")
def policies() -> PolicySet:
    return PolicySet.load(CONFIG / "policies.yaml")


@pytest.fixture
def settings() -> Settings:
    return Settings(
        provider_mode="mock",
        models_path=CONFIG / "models.yaml",
        policies_path=CONFIG / "policies.yaml",
        # Instant, so the suite never sleeps.
        mock_latency_scale=0.0,
        telemetry_max_records=50,
    ).validated()


@pytest.fixture
def runtime(settings: Settings) -> RouterRuntime:
    return RouterRuntime(settings)


@pytest.fixture
def tiny_registry() -> ModelRegistry:
    """Three models, one per tier, with round numbers.

    Prices and speeds are powers-of-ten apart so expected costs and latencies
    can be computed by hand in the assertions.
    """
    return ModelRegistry.from_dict(
        {
            "models": [
                {
                    "id": "cheap",
                    "provider": "mock",
                    "model_name": "cheap-1",
                    "price_in_per_mtok": 1.0,
                    "price_out_per_mtok": 1.0,
                    "context_window": 10_000,
                    "max_output_tokens": 1_000,
                    "ttft_ms": 100.0,
                    "output_tokens_per_sec": 100.0,
                    "quality": 0.50,
                    "capabilities": ["json_mode"],
                },
                {
                    "id": "mid",
                    "provider": "mock",
                    "model_name": "mid-1",
                    "price_in_per_mtok": 10.0,
                    "price_out_per_mtok": 10.0,
                    "context_window": 100_000,
                    "max_output_tokens": 10_000,
                    "ttft_ms": 200.0,
                    "output_tokens_per_sec": 50.0,
                    "quality": 0.75,
                    "capabilities": ["json_mode", "vision"],
                },
                {
                    "id": "strong",
                    "provider": "other",
                    "model_name": "strong-1",
                    "price_in_per_mtok": 100.0,
                    "price_out_per_mtok": 100.0,
                    "context_window": 1_000_000,
                    "max_output_tokens": 100_000,
                    "ttft_ms": 400.0,
                    "output_tokens_per_sec": 25.0,
                    "quality": 0.95,
                    "capabilities": ["json_mode", "vision", "tool_use"],
                },
            ]
        }
    )


@pytest.fixture
def tiny_policies() -> PolicySet:
    return PolicySet.from_dict(
        {
            "default_policy": "even",
            "policies": {
                "even": {"weights": {"cost": 1, "latency": 1, "quality": 1}},
                "cheapest": {"weights": {"cost": 1}},
                "fastest": {"weights": {"latency": 1}},
                "best": {"weights": {"quality": 1}},
            },
        }
    )
