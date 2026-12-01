"""OpenAI-compatible provider, over raw HTTP.

Deliberately thin, and deliberately disabled in config/models.yaml. Two honest
caveats:

  * Its registry rows ship unpriced. I will not guess another vendor's rate
    card -- a wrong price does not break the router, it quietly corrupts every
    cost comparison it makes, which is worse. Fill in the real numbers from the
    provider's pricing page before enabling.
  * Raw HTTP rather than a vendor SDK keeps the dependency surface to httpx,
    which the project already needs. Any OpenAI-compatible endpoint
    (vLLM, LiteLLM, Together, a gateway) works by repointing base_url.
"""
from __future__ import annotations

import time

from router.providers.base import (
    CompletionResult,
    ProviderError,
    ProviderNotConfigured,
)
from router.registry import ModelSpec


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(
        self, api_key: str | None = None, base_url: str = "https://api.openai.com/v1"
    ) -> None:
        if not api_key:
            raise ProviderNotConfigured(
                "OPENAI_API_KEY is not set; the openai provider cannot be used"
            )
        try:
            import httpx  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ProviderNotConfigured(
                "httpx is required for the openai provider; pip install httpx"
            ) from exc
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def complete(
        self,
        *,
        spec: ModelSpec,
        prompt: str,
        system: str | None = None,
        max_output_tokens: int = 4096,
        effort: str | None = None,
    ) -> CompletionResult:
        import httpx

        if spec.model_name == "REPLACE-ME":
            raise ProviderNotConfigured(
                f"model {spec.id!r} still has the placeholder model_name and price "
                f"of 0.0 -- set both in config/models.yaml before enabling it, or "
                f"the cost objective is routing on fiction"
            )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": spec.model_name,
                        "messages": messages,
                        "max_completion_tokens": min(
                            max_output_tokens, spec.max_output_tokens
                        ),
                    },
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"openai endpoint returned {exc.response.status_code}: "
                f"{exc.response.text[:200]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"could not reach {self.base_url}: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
        output_tokens = int(usage.get("completion_tokens") or max(1, len(text) // 4))

        return CompletionResult(
            text=text,
            model=str(data.get("model") or spec.model_name),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=spec.cost_usd(input_tokens, output_tokens),
            stop_reason=choice.get("finish_reason"),
            meta={"provider": self.name, "base_url": self.base_url},
        )
