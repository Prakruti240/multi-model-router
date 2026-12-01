"""Local provider (Ollama), for the local_only policy.

Exists so "data must not leave this host" can be a routing constraint rather
than a deployment decision. Its price really is zero, which makes it the one
row in the registry whose cost figure needs no verification.
"""
from __future__ import annotations

import time

from router.providers.base import (
    CompletionResult,
    ProviderError,
    ProviderNotConfigured,
)
from router.registry import ModelSpec


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        try:
            import httpx  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ProviderNotConfigured(
                "httpx is required for the ollama provider; pip install httpx"
            ) from exc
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

        payload = {
            "model": spec.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": min(max_output_tokens, spec.max_output_tokens)},
        }
        if system:
            payload["system"] = system

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"ollama returned {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"could not reach ollama at {self.base_url} -- is it running? ({exc})"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        # Ollama reports exact token counts; fall back to an estimate only if a
        # given build omits them.
        input_tokens = int(data.get("prompt_eval_count") or max(1, len(prompt) // 4))
        output_tokens = int(data.get("eval_count") or 0)
        text = str(data.get("response") or "")
        if not output_tokens:
            output_tokens = max(1, len(text) // 4)

        return CompletionResult(
            text=text,
            model=spec.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=spec.cost_usd(input_tokens, output_tokens),
            stop_reason=data.get("done_reason"),
            meta={"provider": self.name, "base_url": self.base_url},
        )
