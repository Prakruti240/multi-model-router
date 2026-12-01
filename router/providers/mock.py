"""Deterministic offline provider.

This is the default, and that is a design decision rather than a placeholder.
The routing logic is the product here; the model call is an implementation
detail behind a seam. Making the default path offline means the engine, the
API, the dashboard, and the whole test suite run with no key, no network, and
no spend -- and run identically on every machine.

It simulates the two things that make routing observable: per-model latency
(scaled down, so a demo does not actually wait 7 seconds) and per-model token
accounting at that model's real rates.
"""
from __future__ import annotations

import asyncio
import hashlib
import time

from router.providers.base import CompletionResult
from router.registry import ModelSpec


class MockProvider:
    """Answers without a network call, deterministically per (model, prompt)."""

    name = "mock"

    def __init__(self, latency_scale: float = 0.0) -> None:
        # 0.0 keeps tests instant. The CLI and server default to a small
        # non-zero scale so the dashboard's latency column is not all zeros.
        if latency_scale < 0:
            raise ValueError("latency_scale must be >= 0")
        self.latency_scale = latency_scale

    async def complete(
        self,
        *,
        spec: ModelSpec,
        prompt: str,
        system: str | None = None,
        max_output_tokens: int = 4096,
        effort: str | None = None,
    ) -> CompletionResult:
        digest = hashlib.sha256(
            f"{spec.id}\x00{system or ''}\x00{prompt}".encode("utf-8")
        ).hexdigest()

        input_tokens = max(1, len(f"{system or ''}{prompt}") // 4)
        # Output length is derived from the hash so it varies per prompt but is
        # stable across runs -- a reproducible cost figure is the point.
        spread = int(digest[:4], 16) % 400
        output_tokens = max(1, min(120 + spread, max_output_tokens, spec.max_output_tokens))

        modelled_latency = spec.latency_ms(output_tokens)
        started = time.perf_counter()
        if self.latency_scale > 0:
            await asyncio.sleep(modelled_latency * self.latency_scale / 1000.0)
        observed = (time.perf_counter() - started) * 1000.0

        text = (
            f"[mock:{spec.id}] {output_tokens} tokens for a "
            f"{input_tokens}-token prompt. digest={digest[:12]}"
        )
        return CompletionResult(
            text=text,
            model=spec.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            # Latency is reported as modelled, not as the scaled sleep we
            # actually took -- otherwise every offline number would be a
            # fraction of reality and the dashboard would mislead.
            latency_ms=modelled_latency,
            cost_usd=spec.cost_usd(input_tokens, output_tokens),
            stop_reason="end_turn",
            meta={
                "provider": self.name,
                "deterministic": True,
                "observed_sleep_ms": round(observed, 2),
                "effort": effort,
            },
        )
