"""What the router actually did, aggregated for the dashboard.

Two principles:

  * Savings are measured, not asserted. Every record stores the counterfactual
    cost of the naive always-use-the-flagship choice for that same request, so
    the headline number is a sum of real per-request comparisons rather than a
    marketing figure.

  * Estimated and actual are kept apart. The estimate drove the decision; the
    actual is what the provider billed. Collapsing them would hide exactly the
    drift you most want to see -- an estimator that is systematically wrong is
    a router making systematically bad choices.

In-process and in-memory: a ring buffer, lost on restart. Fine for a single
service and a live dashboard; swap in Redis or a timeseries DB behind the same
two methods if you need it to survive.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from router.engine import RoutingDecision
from router.providers.base import CompletionResult


@dataclass(frozen=True)
class RouteRecord:
    ts: float
    policy: str
    model_id: str
    provider: str
    task: str
    tier: str
    complexity: float
    required_quality: float
    est_cost_usd: float
    est_latency_ms: float
    baseline_model_id: str | None
    baseline_cost_usd: float
    executed: bool = False
    actual_cost_usd: float | None = None
    actual_latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_saved: int = 0
    error: str | None = None
    prompt_preview: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "policy": self.policy,
            "model_id": self.model_id,
            "provider": self.provider,
            "task": self.task,
            "tier": self.tier,
            "complexity": self.complexity,
            "required_quality": self.required_quality,
            "est_cost_usd": self.est_cost_usd,
            "est_latency_ms": round(self.est_latency_ms, 1),
            "baseline_model_id": self.baseline_model_id,
            "baseline_cost_usd": self.baseline_cost_usd,
            "executed": self.executed,
            "actual_cost_usd": self.actual_cost_usd,
            "actual_latency_ms": (
                round(self.actual_latency_ms, 1)
                if self.actual_latency_ms is not None
                else None
            ),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tokens_saved": self.tokens_saved,
            "error": self.error,
            "prompt_preview": self.prompt_preview,
        }


@dataclass
class _Bucket:
    count: int = 0
    est_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    est_latency_ms: float = 0.0
    actual_cost_usd: float = 0.0
    executed: int = 0
    tokens_saved: int = 0

    def add(self, record: RouteRecord) -> None:
        self.count += 1
        self.est_cost_usd += record.est_cost_usd
        self.baseline_cost_usd += record.baseline_cost_usd
        self.est_latency_ms += record.est_latency_ms
        self.tokens_saved += record.tokens_saved
        if record.executed and record.actual_cost_usd is not None:
            self.executed += 1
            self.actual_cost_usd += record.actual_cost_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "est_cost_usd": round(self.est_cost_usd, 8),
            "baseline_cost_usd": round(self.baseline_cost_usd, 8),
            "savings_usd": round(self.baseline_cost_usd - self.est_cost_usd, 8),
            "avg_est_latency_ms": (
                round(self.est_latency_ms / self.count, 1) if self.count else 0.0
            ),
            "executed": self.executed,
            "actual_cost_usd": round(self.actual_cost_usd, 8),
            "tokens_saved": self.tokens_saved,
        }


class Telemetry:
    """Thread-safe counters plus a bounded tail of recent decisions."""

    def __init__(self, max_records: int = 500) -> None:
        if max_records < 1:
            raise ValueError("max_records must be >= 1")
        self._lock = threading.Lock()
        self._max_records = max_records
        self._records: deque[RouteRecord] = deque(maxlen=max_records)
        self._by_model: dict[str, _Bucket] = {}
        self._by_policy: dict[str, _Bucket] = {}
        self._by_task: dict[str, _Bucket] = {}
        self._by_tier: dict[str, _Bucket] = {}
        self._totals = _Bucket()
        self._errors = 0
        self._started_at = time.time()

    def record(
        self,
        decision: RoutingDecision,
        completion: CompletionResult | None = None,
        error: str | None = None,
        prompt: str = "",
        tokens_saved: int = 0,
    ) -> RouteRecord:
        preview = " ".join(prompt.split())[:120]
        record = RouteRecord(
            ts=time.time(),
            policy=decision.policy.name,
            model_id=decision.model_id,
            provider=decision.spec.provider,
            task=decision.features.task,
            tier=decision.features.tier(),
            complexity=decision.features.complexity,
            required_quality=decision.features.required_quality,
            est_cost_usd=decision.chosen.candidate.est_cost_usd,
            est_latency_ms=decision.chosen.candidate.est_latency_ms,
            baseline_model_id=decision.baseline.model_id,
            baseline_cost_usd=decision.baseline.est_cost_usd,
            executed=completion is not None,
            actual_cost_usd=completion.cost_usd if completion else None,
            actual_latency_ms=completion.latency_ms if completion else None,
            input_tokens=completion.input_tokens if completion else None,
            output_tokens=completion.output_tokens if completion else None,
            tokens_saved=tokens_saved,
            error=error,
            prompt_preview=preview,
        )

        with self._lock:
            self._records.append(record)
            self._totals.add(record)
            for index, key in (
                (self._by_model, record.model_id),
                (self._by_policy, record.policy),
                (self._by_task, record.task),
                (self._by_tier, record.tier),
            ):
                index.setdefault(key, _Bucket()).add(record)
            if error:
                self._errors += 1
        return record

    def snapshot(self, recent: int = 25) -> dict[str, Any]:
        with self._lock:
            totals = self._totals
            baseline = totals.baseline_cost_usd
            savings = baseline - totals.est_cost_usd
            return {
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "totals": {
                    **totals.as_dict(),
                    "savings_pct": round(savings / baseline * 100.0, 2)
                    if baseline > 0
                    else 0.0,
                    "errors": self._errors,
                },
                "by_model": {
                    key: bucket.as_dict()
                    for key, bucket in sorted(
                        self._by_model.items(), key=lambda kv: -kv[1].count
                    )
                },
                "by_policy": {k: v.as_dict() for k, v in sorted(self._by_policy.items())},
                "by_task": {k: v.as_dict() for k, v in sorted(self._by_task.items())},
                "by_tier": {k: v.as_dict() for k, v in sorted(self._by_tier.items())},
                "recent": [
                    record.as_dict() for record in list(self._records)[-recent:][::-1]
                ],
            }

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._by_model.clear()
            self._by_policy.clear()
            self._by_task.clear()
            self._by_tier.clear()
            self._totals = _Bucket()
            self._errors = 0
            self._started_at = time.time()
