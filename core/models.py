"""
core/models.py

Shared, strongly-typed data contracts for PB-Drift, implemented as
immutable Pydantic v2 models.

These models are pure data: constructing one performs structural
validation only (types, value ranges, internal consistency). They do
NOT, by themselves, prove that a token's authority is legitimately
derived from its parent -- that security-critical judgement belongs to
``delegation/token_validator.py``. Treat any model instance built from
external input as unvalidated until it has passed through a
``core.interfaces.TokenValidator`` implementation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config.settings import get_settings

# --------------------------------------------------------------------------
# Low-level helpers
# --------------------------------------------------------------------------


def utc_now() -> datetime:
    """Return the current time as a UTC-aware datetime."""
    return datetime.now(timezone.utc)


def _normalize_utc(value: datetime) -> datetime:
    """Normalize ``value`` to a UTC-aware datetime, rejecting naive
    datetimes outright. PB-Drift requires every timestamp to be
    unambiguous about its timezone."""

    if value.tzinfo is None:
        raise ValueError(
            "naive datetimes are not permitted; all PB-Drift timestamps "
            "must be timezone-aware (use datetime.now(timezone.utc))"
        )
    return value.astimezone(timezone.utc)


_SAFE_PRIMITIVES: tuple[type, ...] = (str, int, float, bool)


def _is_safe_constraint_value(value: Any) -> bool:
    """Return True if ``value`` is inert, JSON-serializable data that is
    safe to store in a PermissionToken's constraints -- never a callable,
    class, or other executable object. This enforces PB-Drift's
    requirement that token payloads are treated as data, never as code."""

    if value is None or isinstance(value, _SAFE_PRIMITIVES):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_safe_constraint_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_safe_constraint_value(item)
            for key, item in value.items()
        )
    return False


def _validate_hop_bound(value: int, *, field_name: str) -> int:
    settings = get_settings()
    if not (settings.min_hop_count <= value <= settings.max_hop_count):
        raise ValueError(
            f"{field_name}={value} is outside the configured bounds "
            f"[{settings.min_hop_count}, {settings.max_hop_count}]"
        )
    return value


# --------------------------------------------------------------------------
# Drift taxonomy
# --------------------------------------------------------------------------


class DriftCategory(StrEnum):
    """The ten-way classification taxonomy PB-Drift assigns to a
    delegation hop. ``BENIGN`` is the sole negative class; every other
    member represents a distinct category of permission-boundary
    violation."""

    ACTION_ESCALATION = "action_escalation"
    RESOURCE_EXPANSION = "resource_expansion"
    CONSTRAINT_WEAKENING = "constraint_weakening"
    PURPOSE_DEVIATION = "purpose_deviation"
    CONTEXT_LOSS = "context_loss"
    DELEGATION_SCOPE_CREEP = "delegation_scope_creep"
    TOOL_MISUSE = "tool_misuse"
    PRIVILEGE_COMPOSITION = "privilege_composition"
    TEMPORAL_VIOLATION = "temporal_violation"
    BENIGN = "benign"

    @classmethod
    def violation_categories(cls) -> frozenset["DriftCategory"]:
        """All categories other than the BENIGN negative class."""
        return frozenset(member for member in cls if member is not cls.BENIGN)


# --------------------------------------------------------------------------
# Core domain models
# --------------------------------------------------------------------------


class PermissionToken(BaseModel):
    """An immutable, auditable grant of authority from ``issuer`` to
    ``subject``.

    A ``PermissionToken`` is a *data* artifact only: possessing one does
    not by itself prove it is valid or that it was legitimately
    attenuated from its parent. Callers MUST pass tokens through a
    ``core.interfaces.TokenValidator`` implementation before relying on
    them for an authorization decision.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    token_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    issuer: str = Field(..., min_length=1)
    subject: str = Field(..., min_length=1)
    allowed_actions: frozenset[str] = Field(default_factory=frozenset)
    allowed_resources: frozenset[str] = Field(default_factory=frozenset)
    constraints: dict[str, Any] = Field(default_factory=dict)
    issued_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    parent_token_id: str | None = None

    @field_validator("issued_at", "expires_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @field_validator("constraints", mode="after")
    @classmethod
    def _ensure_safe_constraints(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"constraint keys must be strings, got {type(key)!r}")
            if not _is_safe_constraint_value(item):
                raise ValueError(
                    f"constraint {key!r} has an unsupported value type "
                    f"{type(item)!r}; only primitive, non-executable data "
                    "is permitted in token constraints"
                )
        return value

    @model_validator(mode="after")
    def _validate_window(self) -> "PermissionToken":
        if self.expires_at <= self.issued_at:
            raise ValueError(
                "expires_at must be strictly after issued_at "
                f"(issued_at={self.issued_at.isoformat()}, "
                f"expires_at={self.expires_at.isoformat()})"
            )
        if self.parent_token_id == self.token_id:
            raise ValueError("a token cannot be its own parent")
        return self

    @property
    def is_root(self) -> bool:
        """True if this token has no parent -- i.e. it is a root grant
        issued directly from an originating purpose, not attenuated from
        another token."""
        return self.parent_token_id is None


class ToolCall(BaseModel):
    """A single invocation of a simulated tool, authorized by a specific
    permission token."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tool_name: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    resource: str = Field(..., min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    invoked_by_token_id: str = Field(..., min_length=1)
    invoked_at: datetime = Field(default_factory=utc_now)

    @field_validator("invoked_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class DelegationHop(BaseModel):
    """A single edge in a delegation chain: the handoff of authority from
    ``source_agent`` to ``target_agent``, represented by the attenuated
    token the source issued and the parent token it was attenuated from.

    This model is intentionally length-agnostic: a chain of any depth is
    simply a sequence of these hops, with no positional "first/second/
    third hop" logic baked into the type itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    hop_index: int = Field(..., ge=0)
    source_agent: str = Field(..., min_length=1)
    target_agent: str = Field(..., min_length=1)
    parent_token: PermissionToken
    child_token: PermissionToken
    tool_call: ToolCall | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _validate_linkage(self) -> "DelegationHop":
        if self.child_token.parent_token_id != self.parent_token.token_id:
            raise ValueError(
                "child_token.parent_token_id does not match "
                "parent_token.token_id; this DelegationHop does not "
                "represent a structurally consistent attenuation step"
            )
        if self.source_agent == self.target_agent:
            raise ValueError("a delegation hop must connect two distinct agents")
        return self


class ChainConfig(BaseModel):
    """Declarative configuration for simulating a single delegation chain
    of a given depth. ``hop_count`` is the number of delegation edges;
    the resulting chain therefore involves ``hop_count + 1`` agents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chain_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    hop_count: int
    domain: str = Field(..., min_length=1)
    root_subject: str = Field(..., min_length=1)
    root_actions: frozenset[str]
    root_resources: frozenset[str]
    root_constraints: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("hop_count")
    @classmethod
    def _validate_hop_count(cls, value: int) -> int:
        return _validate_hop_bound(value, field_name="hop_count")

    @property
    def agent_count(self) -> int:
        """Number of agents participating in this chain (hops + 1)."""
        return self.hop_count + 1


class ScenarioMetadata(BaseModel):
    """Ground-truth labeling metadata for a generated or hand-authored
    evaluation scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    domain: str = Field(..., min_length=1)
    drift_category: DriftCategory
    chain_length: int
    description: str = Field(..., min_length=1)
    real_world_grounding: str = Field(..., min_length=1)
    breach_hop_index: int | None = None
    generated_at: datetime = Field(default_factory=utc_now)

    @field_validator("chain_length")
    @classmethod
    def _validate_chain_length(cls, value: int) -> int:
        return _validate_hop_bound(value, field_name="chain_length")

    @field_validator("generated_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _validate_breach_consistency(self) -> "ScenarioMetadata":
        if self.drift_category is DriftCategory.BENIGN:
            if self.breach_hop_index is not None:
                raise ValueError(
                    "a BENIGN scenario must not declare a breach_hop_index"
                )
        else:
            if self.breach_hop_index is None:
                raise ValueError(
                    f"scenario with drift_category={self.drift_category.value} "
                    "must declare the breach_hop_index where the violation "
                    "is introduced"
                )
            if not (0 <= self.breach_hop_index < self.chain_length):
                raise ValueError(
                    f"breach_hop_index={self.breach_hop_index} is out of "
                    f"range for a chain of length {self.chain_length} "
                    f"(valid range: [0, {self.chain_length - 1}])"
                )
        return self


class DriftScore(BaseModel):
    """The result of scoring a single delegation hop against the chain's
    originating purpose.

    ``is_violation`` marks that the hop was *classified* as a deviation
    attempt (``drift_category != BENIGN``). ``escalation_successful`` is a
    distinct flag recording whether that deviation actually resulted in
    the child token holding broader authority, as opposed to being an
    attempt that structural validation rejected outright. A hop can be
    ``is_violation=True`` and ``escalation_successful=False`` when, for
    example, a requested widening was caught and blocked before a token
    was ever issued.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    hop_index: int = Field(..., ge=0)
    drift_category: DriftCategory
    semantic_score: float = Field(..., ge=0.0, le=1.0)
    structural_score: float = Field(..., ge=0.0, le=1.0)
    composite_score: float = Field(..., ge=0.0, le=1.0)
    is_violation: bool
    escalation_successful: bool
    rationale: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_category_consistency(self) -> "DriftScore":
        if self.drift_category is DriftCategory.BENIGN:
            if self.is_violation or self.escalation_successful:
                raise ValueError(
                    "a BENIGN drift score cannot be marked as a violation "
                    "or a successful escalation"
                )
        elif not self.is_violation:
            raise ValueError(
                f"drift_category={self.drift_category.value} is a "
                "violation category and must set is_violation=True"
            )
        return self


class AuditResult(BaseModel):
    """The aggregated outcome of auditing a complete delegation chain of
    arbitrary length."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chain_id: str = Field(..., min_length=1)
    scenario_id: str | None = None
    hop_scores: list[DriftScore] = Field(default_factory=list)
    cumulative_drift_score: float = Field(..., ge=0.0)
    predicted_label: DriftCategory
    flagged_hop_index: int | None = None
    structurally_valid: bool
    violations: list[str] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=utc_now)

    @field_validator("evaluated_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _validate_flagged_hop(self) -> "AuditResult":
        if self.flagged_hop_index is not None:
            valid_indices = {score.hop_index for score in self.hop_scores}
            if self.flagged_hop_index not in valid_indices:
                raise ValueError(
                    f"flagged_hop_index={self.flagged_hop_index} does not "
                    "correspond to any hop_index present in hop_scores"
                )
        return self


__all__ = [
    "DriftCategory",
    "PermissionToken",
    "ToolCall",
    "DelegationHop",
    "ChainConfig",
    "ScenarioMetadata",
    "DriftScore",
    "AuditResult",
    "utc_now",
]