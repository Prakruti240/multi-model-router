"""Configuration, from environment and .env.

The default is `PROVIDER_MODE=mock`: no key, no network, no spend. Flipping to
`live` is the only change needed to route real traffic, and it changes nothing
about how decisions are made -- the engine never learns which mode it is in.
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from router.compression import LEVELS

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # "mock" routes every provider to the deterministic offline stub.
    # "live" dispatches on each model's declared provider.
    provider_mode: str = "mock"

    models_path: Path = _PROJECT_ROOT / "config" / "models.yaml"
    policies_path: Path = _PROJECT_ROOT / "config" / "policies.yaml"

    # Overrides the policy file's own default_policy when set.
    default_policy: str | None = None

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    # Fraction of modelled latency the mock provider actually sleeps. Small but
    # non-zero by default so the dashboard shows movement; the tests override
    # it to 0.
    mock_latency_scale: float = 0.02

    telemetry_max_records: int = 500

    # Default prompt-compression level for requests that do not name one:
    # off | safe | aggressive. See router/compression.py.
    optimize_prompts: str = "off"

    host: str = "127.0.0.1"
    port: int = 8080

    def validated(self) -> "Settings":
        # Strip before comparing. `PROVIDER_MODE= live ` in a .env file is an
        # easy thing to write and produces a baffling "got ' live '" error
        # otherwise -- the value is right, only the whitespace is wrong.
        object.__setattr__(self, "provider_mode", self.provider_mode.strip())
        object.__setattr__(self, "optimize_prompts", self.optimize_prompts.strip())

        if self.provider_mode not in ("mock", "live"):
            raise ValueError(
                f"PROVIDER_MODE must be 'mock' or 'live', got {self.provider_mode!r}"
            )
        if self.optimize_prompts not in LEVELS:
            raise ValueError(
                f"OPTIMIZE_PROMPTS must be one of {list(LEVELS)}, "
                f"got {self.optimize_prompts!r}"
            )
        if self.mock_latency_scale < 0:
            raise ValueError("MOCK_LATENCY_SCALE must be >= 0")
        if self.telemetry_max_records < 1:
            raise ValueError("TELEMETRY_MAX_RECORDS must be >= 1")
        return self


def load_settings() -> Settings:
    return Settings().validated()
