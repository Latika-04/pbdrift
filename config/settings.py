"""
config/settings.py

Centralized, environment-driven configuration for PB-Drift.

This module is the lowest layer of the dependency graph: it imports
nothing from the rest of the codebase, and every other module may safely
import from it. All tunable parameters that affect correctness-critical
behaviour (token lifetimes, chain-length bounds, drift-scoring weights)
are declared here instead of being hardcoded inside business logic, so
experiments across 3-6 hop chains can be reconfigured without touching
core code.
"""

from __future__ import annotations

import logging
import sys
import time
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for PB-Drift, overridable via environment
    variables prefixed with ``PBDRIFT_`` (e.g. ``PBDRIFT_MAX_HOP_COUNT=6``)."""

    model_config = SettingsConfigDict(
        env_prefix="PBDRIFT_",
        case_sensitive=False,
        extra="ignore",
    )

    environment: Literal["development", "testing", "production"] = "development"
    log_level: str = "INFO"

    # --- Delegation chain bounds ---------------------------------------
    # A "hop" is a single delegation edge between two agents. PB-Drift is
    # explicitly designed to evaluate chains of variable depth; these
    # bounds are the only place hop-count limits are declared.
    min_hop_count: int = Field(default=3, ge=1)
    max_hop_count: int = Field(default=6, ge=1)

    # --- Token lifecycle -------------------------------------------------
    default_token_ttl_seconds: int = Field(default=3600, gt=0)
    clock_skew_seconds: int = Field(
        default=5,
        ge=0,
        description=(
            "Tolerance applied when comparing token timestamps to the "
            "current time, to absorb benign clock drift between components."
        ),
    )

    # --- Drift scoring defaults (consumed by later modules; declared here
    # so experiment configuration stays centralized) ---------------------
    drift_semantic_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    drift_structural_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    drift_violation_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    random_seed: int = 42

    @model_validator(mode="after")
    def _validate_bounds(self) -> "Settings":
        if self.max_hop_count < self.min_hop_count:
            raise ValueError(
                "max_hop_count must be >= min_hop_count "
                f"(got min={self.min_hop_count}, max={self.max_hop_count})"
            )
        weight_sum = self.drift_semantic_weight + self.drift_structural_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                "drift_semantic_weight + drift_structural_weight must sum "
                f"to 1.0 (got {weight_sum})"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` singleton.

    Cached so repeated calls across modules do not re-parse the
    environment. Tests that need a fresh configuration should call
    ``get_settings.cache_clear()`` before instantiating a new ``Settings``.
    """

    return Settings()


def configure_logging(settings: Settings | None = None) -> None:
    """Configure the ``pb_drift`` root logger with a UTC-stamped,
    deterministic format. Idempotent: safe to call multiple times."""

    settings = settings or get_settings()
    root = logging.getLogger("pb_drift")
    if root.handlers:
        root.setLevel(settings.log_level.upper())
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger nested under the ``pb_drift`` root
    logger, ensuring logging is configured first."""

    configure_logging()
    return logging.getLogger(f"pb_drift.{name}")