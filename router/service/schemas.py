"""Request/response models for the HTTP surface."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from router.features import TASKS, RequestSpec

_EFFORTS = ("low", "medium", "high", "xhigh", "max")


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=400_000)
    system: str | None = Field(default=None, max_length=200_000)
    policy: str | None = None
    task: str | None = Field(
        default=None,
        description=f"Override task detection. One of: {', '.join(TASKS)}",
    )
    max_output_tokens: int = Field(default=4096, ge=1, le=128_000)
    expected_output_tokens: int | None = Field(default=None, ge=1, le=128_000)
    has_images: bool = False
    needs_tools: bool = False
    needs_json: bool = False
    needs_thinking: bool = False
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    require_capabilities: list[str] = Field(default_factory=list)
    optimize: Literal["off", "safe", "aggressive"] | None = Field(
        default=None,
        description=(
            "Prompt-compression level. Omit to use the OPTIMIZE_PROMPTS default."
        ),
    )

    @field_validator("task")
    @classmethod
    def _known_task(cls, value: str | None) -> str | None:
        if value is not None and value not in TASKS:
            raise ValueError(f"task must be one of {list(TASKS)}")
        return value

    def to_spec(self) -> RequestSpec:
        return RequestSpec(
            prompt=self.prompt,
            system=self.system,
            task=self.task,
            max_output_tokens=self.max_output_tokens,
            expected_output_tokens=self.expected_output_tokens,
            has_images=self.has_images,
            needs_tools=self.needs_tools,
            needs_json=self.needs_json,
            needs_thinking=self.needs_thinking,
            effort=self.effort,
            require_capabilities=frozenset(self.require_capabilities),
            optimize=self.optimize,
        )


class OptimizeRequest(BaseModel):
    """Preview compression on its own, without routing or calling a model."""

    text: str = Field(min_length=1, max_length=400_000)
    level: Literal["off", "safe", "aggressive"] = "safe"


class ModelOut(BaseModel):
    id: str
    provider: str
    model_name: str
    display_name: str
    enabled: bool
    price_in_per_mtok: float
    price_out_per_mtok: float
    context_window: int
    max_output_tokens: int
    ttft_ms: float
    output_tokens_per_sec: float
    quality: float
    quality_by_task: dict[str, float]
    capabilities: list[str]


class ErrorOut(BaseModel):
    error: str
    detail: str
    rejected: list[dict[str, Any]] = Field(default_factory=list)
