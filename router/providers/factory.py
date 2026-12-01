"""Provider resolution.

Providers are built lazily and cached. Lazily matters: importing the Anthropic
SDK or demanding an OpenAI key at startup would make the whole service
unstartable because of a model nobody routed to. A provider should only have to
exist at the moment the engine actually picks one of its models.
"""
from __future__ import annotations

from router.providers.base import LLMProvider, ProviderNotConfigured
from router.providers.mock import MockProvider
from router.settings import Settings


class ProviderPool:
    """Maps a provider name to a live client, honouring mock mode."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: dict[str, LLMProvider] = {}
        self.mode = settings.provider_mode

    def get(self, provider_name: str) -> LLMProvider:
        key = "mock" if self.mode == "mock" else provider_name
        if key not in self._cache:
            self._cache[key] = self._build(key)
        return self._cache[key]

    def _build(self, provider_name: str) -> LLMProvider:
        settings = self._settings
        if provider_name == "mock":
            return MockProvider(latency_scale=settings.mock_latency_scale)

        if provider_name == "anthropic":
            from router.providers.anthropic_provider import AnthropicProvider

            return AnthropicProvider(api_key=settings.anthropic_api_key)

        if provider_name == "openai":
            from router.providers.openai import OpenAICompatibleProvider

            return OpenAICompatibleProvider(
                api_key=settings.openai_api_key, base_url=settings.openai_base_url
            )

        if provider_name == "ollama":
            from router.providers.ollama import OllamaProvider

            return OllamaProvider(base_url=settings.ollama_base_url)

        raise ProviderNotConfigured(
            f"no adapter for provider {provider_name!r}. Add one in "
            f"router/providers/ and register it here."
        )
