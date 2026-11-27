"""
core/exceptions.py

Exception hierarchy for PB-Drift's authorization and delegation layer.

Every exception carries an optional ``details`` mapping so that callers
(audit logging, scenario evaluation, API error handlers) can surface
structured context without parsing exception message strings.
"""

from __future__ import annotations

from typing import Any


class PBDriftError(Exception):
    """Base class for every exception raised by PB-Drift's core and
    delegation layers."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.details:
            return f"{self.message} | details={self.details}"
        return self.message


class ChainConfigurationError(PBDriftError):
    """Raised when a requested delegation-chain configuration (e.g. hop
    count) falls outside the bounds PB-Drift is configured to support."""


class TokenError(PBDriftError):
    """Base class for all permission-token related failures."""


class TokenExpiredError(TokenError):
    """Raised when a token is presented after its ``expires_at`` timestamp."""


class TokenNotYetValidError(TokenError):
    """Raised when a token is presented before its ``issued_at`` timestamp."""


class InvalidParentTokenError(TokenError):
    """Raised when a child token's declared parent relationship is
    structurally inconsistent with the claimed parent token (wrong
    ``parent_token_id``, child issued before parent, or a missing root)."""


class PermissionEscalationError(TokenError):
    """Raised when a child token requests or holds actions or resources
    that are not a subset of its parent token's grants."""


class TemporalEscalationError(TokenError):
    """Raised when a child token's validity window would outlive its
    parent token's validity window."""


class DelegationCycleError(TokenError):
    """Raised when a delegation chain contains a repeated token, implying
    a cycle in the delegation graph."""


class ConstraintViolationError(TokenError):
    """Raised when a child token's constraints are less restrictive than
    (or incomparable to, where comparability is required) its parent's
    constraints for the same constraint key."""