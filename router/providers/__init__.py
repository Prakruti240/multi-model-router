"""Provider adapters. One class per vendor, all behind router.providers.base."""
from __future__ import annotations

from router.providers.base import (
    CompletionResult,
    LLMProvider,
    ProviderError,
    ProviderNotConfigured,
)
from router.providers.factory import ProviderPool
from router.providers.mock import MockProvider

__all__ = [
    "CompletionResult",
    "LLMProvider",
    "MockProvider",
    "ProviderError",
    "ProviderNotConfigured",
    "ProviderPool",
]
