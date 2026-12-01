"""Policies: the caller's intent, as weights plus hard constraints.

The split matters. Weights express a preference and are resolved by arithmetic;
constraints express a rule and are resolved by exclusion. A latency budget that
merely down-weighted slow models would still let a slow model win if it were
cheap enough -- which is not what "must answer within 6 seconds" means.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

OBJECTIVES = ("cost", "latency", "quality")


class PolicyError(ValueError):
    """Raised when a policy file is malformed."""


@dataclass(frozen=True)
class Weights:
    """Relative importance of each objective. Always sums to 1."""

    cost: float
    latency: float
    quality: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any], policy_name: str) -> Weights:
        unknown = set(raw) - set(OBJECTIVES)
        if unknown:
            raise PolicyError(
                f"policy {policy_name!r}: unknown weight keys {sorted(unknown)}; "
                f"known: {list(OBJECTIVES)}"
            )
        values = {name: float(raw.get(name, 0.0)) for name in OBJECTIVES}
        for name, value in values.items():
            if value < 0:
                raise PolicyError(
                    f"policy {policy_name!r}: weight {name!r} must be >= 0, got {value}"
                )
        total = sum(values.values())
        if total <= 0:
            raise PolicyError(
                f"policy {policy_name!r}: weights sum to 0 -- there is nothing to optimise"
            )
        # Normalising means operators can write {cost: 2, quality: 1} and mean
        # the same thing as {cost: 0.667, quality: 0.333}.
        return cls(**{name: value / total for name, value in values.items()})

    def as_dict(self) -> dict[str, float]:
        return {"cost": self.cost, "latency": self.latency, "quality": self.quality}


@dataclass(frozen=True)
class Constraints:
    """Hard gates. A violation removes the model from consideration."""

    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    min_quality: float | None = None
    require: frozenset[str] = frozenset()
    exclude_providers: frozenset[str] = frozenset()

    @classmethod
    def from_dict(cls, raw: dict[str, Any], policy_name: str) -> Constraints:
        known = {
            "max_cost_usd",
            "max_latency_ms",
            "min_quality",
            "require",
            "exclude_providers",
        }
        unknown = set(raw) - known
        if unknown:
            raise PolicyError(
                f"policy {policy_name!r}: unknown constraint keys {sorted(unknown)}; "
                f"known: {sorted(known)}"
            )

        def positive(key: str) -> float | None:
            if raw.get(key) is None:
                return None
            value = float(raw[key])
            if value <= 0:
                raise PolicyError(
                    f"policy {policy_name!r}: {key} must be > 0, got {value}"
                )
            return value

        min_quality = raw.get("min_quality")
        if min_quality is not None:
            min_quality = float(min_quality)
            if not 0.0 <= min_quality <= 1.0:
                raise PolicyError(
                    f"policy {policy_name!r}: min_quality must be in [0, 1], "
                    f"got {min_quality}"
                )

        return cls(
            max_cost_usd=positive("max_cost_usd"),
            max_latency_ms=positive("max_latency_ms"),
            min_quality=min_quality,
            require=frozenset(str(c) for c in raw.get("require") or []),
            exclude_providers=frozenset(
                str(p) for p in raw.get("exclude_providers") or []
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.max_cost_usd is not None:
            out["max_cost_usd"] = self.max_cost_usd
        if self.max_latency_ms is not None:
            out["max_latency_ms"] = self.max_latency_ms
        if self.min_quality is not None:
            out["min_quality"] = self.min_quality
        if self.require:
            out["require"] = sorted(self.require)
        if self.exclude_providers:
            out["exclude_providers"] = sorted(self.exclude_providers)
        return out


@dataclass(frozen=True)
class Policy:
    name: str
    weights: Weights
    constraints: Constraints = field(default_factory=Constraints)
    description: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "weights": self.weights.as_dict(),
            "constraints": self.constraints.as_dict(),
        }


class PolicySet:
    def __init__(self, policies: dict[str, Policy], default: str) -> None:
        if not policies:
            raise PolicyError("no policies defined")
        if default not in policies:
            raise PolicyError(
                f"default_policy {default!r} is not defined; "
                f"available: {sorted(policies)}"
            )
        self._policies = dict(policies)
        self.default_name = default

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicySet:
        raw_policies = data.get("policies")
        if not isinstance(raw_policies, dict):
            raise PolicyError("policy file must contain a top-level 'policies' mapping")

        policies: dict[str, Policy] = {}
        for name, raw in raw_policies.items():
            if not isinstance(raw, dict):
                raise PolicyError(f"policy {name!r} must be a mapping")
            if "weights" not in raw:
                raise PolicyError(f"policy {name!r}: missing 'weights'")
            policies[str(name)] = Policy(
                name=str(name),
                weights=Weights.from_dict(raw["weights"] or {}, str(name)),
                constraints=Constraints.from_dict(raw.get("constraints") or {}, str(name)),
                description=" ".join(str(raw.get("description") or "").split()),
            )

        default = str(data.get("default_policy") or next(iter(policies)))
        return cls(policies, default)

    @classmethod
    def load(cls, path: str | Path) -> PolicySet:
        path = Path(path)
        if not path.is_file():
            raise PolicyError(f"policy file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        try:
            return cls.from_dict(data)
        except PolicyError as exc:
            raise PolicyError(f"{path}: {exc}") from exc

    def get(self, name: str | None = None) -> Policy:
        key = name or self.default_name
        try:
            return self._policies[key]
        except KeyError:
            raise PolicyError(
                f"unknown policy {key!r}; available: {sorted(self._policies)}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._policies)

    def all(self) -> list[Policy]:
        return [self._policies[name] for name in self.names()]
