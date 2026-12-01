"""Anthropic provider, via the official `anthropic` SDK.

Everything model-version-specific lives here, driven by the capabilities the
registry declares -- so the engine never needs to know that Haiku 4.5 rejects
`output_config.effort` or that fast mode needs a beta flag. Declare the
capability in models.yaml and this adapter does the right thing.

Specifically:

  adaptive_thinking -> thinking={"type": "adaptive"}. Never budget_tokens:
                       that form is removed on Opus 5 / Sonnet 5 / Fable 5 and
                       returns a 400.
  effort_control    -> output_config={"effort": ...}. Gated because effort
                       errors on Haiku 4.5, and the capability gate in
                       features.extract() already keeps effort-bearing requests
                       away from models without it.
  fast_mode         -> beta endpoint + speed="fast". Fast mode has its own rate
                       limit, so a 429 here drops speed and retries standard
                       rather than failing the request.
  refusal_fallback  -> server-side fallbacks, so a policy decline is rescued
                       inside the same call instead of surfacing as an error.

This adapter cannot be exercised offline, so it is untested by the suite --
which is exactly why its behaviour is driven by declarative capabilities
rather than by branching on model-name substrings.
"""
from __future__ import annotations

import time
from typing import Any

from router.providers.base import (
    CompletionResult,
    ProviderError,
    ProviderNotConfigured,
)
from router.registry import ModelSpec

# Cache-aware input pricing multipliers. Writing to the cache costs ~1.25x the
# base input rate; reading from it ~0.1x. Ignoring these would misreport the
# cost of any cached workload by roughly an order of magnitude.
_CACHE_WRITE_MULTIPLIER = 1.25
_CACHE_READ_MULTIPLIER = 0.10

# Above this, the SDK wants streaming or the request risks an HTTP timeout.
_STREAM_ABOVE_MAX_TOKENS = 16_000

# Model that rescues a policy decline when refusal_fallback is declared.
_REFUSAL_FALLBACK_MODEL = "claude-opus-4-8"
_REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-06-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ProviderNotConfigured(
                "the 'anthropic' package is not installed; "
                "pip install anthropic, or run with LLM_PROVIDER=mock"
            ) from exc

        # A bare constructor is correct here: the SDK resolves ANTHROPIC_API_KEY,
        # then ANTHROPIC_AUTH_TOKEN, then an `ant auth login` profile. An unset
        # env var does not mean there are no credentials, so we only pass a key
        # when one was explicitly configured.
        self._client = AsyncAnthropic(api_key=api_key) if api_key else AsyncAnthropic()

    def _billable_input_tokens(self, usage: Any) -> float:
        base = float(getattr(usage, "input_tokens", 0) or 0)
        created = float(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        read = float(getattr(usage, "cache_read_input_tokens", 0) or 0)
        return (
            base
            + created * _CACHE_WRITE_MULTIPLIER
            + read * _CACHE_READ_MULTIPLIER
        )

    def _build_request(
        self,
        spec: ModelSpec,
        prompt: str,
        system: str | None,
        max_output_tokens: int,
        effort: str | None,
        *,
        fast: bool,
    ) -> tuple[dict[str, Any], bool]:
        max_tokens = max(1, min(max_output_tokens, spec.max_output_tokens))
        kwargs: dict[str, Any] = {
            "model": spec.model_name,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system

        if "adaptive_thinking" in spec.capabilities:
            # display defaults to "omitted" on current models, which looks like
            # a long pause to anyone streaming. Ask for the summary.
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        if effort and "effort_control" in spec.capabilities:
            kwargs["output_config"] = {"effort": effort}

        betas: list[str] = []
        if fast:
            kwargs["speed"] = "fast"
            betas.extend(spec.extra.get("betas") or ["fast-mode-2026-02-01"])
        if "refusal_fallback" in spec.capabilities:
            betas.append(_REFUSAL_FALLBACK_BETA)
            kwargs["fallbacks"] = [{"model": _REFUSAL_FALLBACK_MODEL}]
        if betas:
            kwargs["betas"] = betas

        return kwargs, bool(betas)

    async def _dispatch(self, kwargs: dict[str, Any], use_beta: bool) -> Any:
        messages = self._client.beta.messages if use_beta else self._client.messages
        if kwargs["max_tokens"] > _STREAM_ABOVE_MAX_TOKENS:
            async with messages.stream(**kwargs) as stream:
                return await stream.get_final_message()
        return await messages.create(**kwargs)

    async def complete(
        self,
        *,
        spec: ModelSpec,
        prompt: str,
        system: str | None = None,
        max_output_tokens: int = 4096,
        effort: str | None = None,
    ) -> CompletionResult:
        import anthropic

        fast = spec.extra.get("speed") == "fast" and "fast_mode" in spec.capabilities
        kwargs, use_beta = self._build_request(
            spec, prompt, system, max_output_tokens, effort, fast=fast
        )

        started = time.perf_counter()
        try:
            response = await self._dispatch(kwargs, use_beta)
        except anthropic.RateLimitError:
            if not fast:
                raise
            # Fast mode is rate-limited separately from standard. Dropping
            # speed is strictly better than failing: same model, same output,
            # just slower and cheaper. Note it invalidates the prompt cache.
            kwargs, use_beta = self._build_request(
                spec, prompt, system, max_output_tokens, effort, fast=False
            )
            response = await self._dispatch(kwargs, use_beta)
        except anthropic.APIStatusError as exc:
            raise ProviderError(
                f"anthropic returned {exc.status_code} for model {spec.model_name!r}: "
                f"{exc.message}"
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"could not reach the Anthropic API: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        # A refusal is an HTTP 200 with stop_reason "refusal" -- check it before
        # reading content, or you will index into an empty list.
        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise ProviderError(
                f"model {spec.model_name!r} declined the request"
                + (f" (category: {category})" if category else "")
            )

        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )

        usage = response.usage
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        billable_input = self._billable_input_tokens(usage)
        cost = (
            billable_input * spec.price_in_per_mtok
            + output_tokens * spec.price_out_per_mtok
        ) / 1_000_000

        return CompletionResult(
            text=text,
            model=getattr(response, "model", spec.model_name),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            stop_reason=getattr(response, "stop_reason", None),
            meta={
                "provider": self.name,
                "request_id": getattr(response, "_request_id", None),
                "cache_read_input_tokens": getattr(
                    usage, "cache_read_input_tokens", 0
                ),
                "cache_creation_input_tokens": getattr(
                    usage, "cache_creation_input_tokens", 0
                ),
                "billable_input_tokens": round(billable_input, 1),
                "speed": kwargs.get("speed", "standard"),
                "betas": kwargs.get("betas", []),
            },
        )
