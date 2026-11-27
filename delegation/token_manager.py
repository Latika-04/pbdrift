"""
delegation/token_manager.py

Issues root PermissionTokens and attenuates them across a delegation
chain of arbitrary length. PB-Drift supports 3-6 hop chains (bounds
configured via ``config.settings``), but this module hardcodes no
specific hop count or positional "T0 / T1 / T2" logic -- it operates
purely on parent -> child token pairs and can be invoked as many times
in sequence as a given chain requires.

TokenManager delegates all security-critical validation to an injected
``core.interfaces.TokenValidator`` (Dependency Inversion): this module
is responsible for *constructing* correctly-narrowed tokens, the
validator is responsible for *proving* they are correctly narrowed. The
manager re-validates its parent input and its own output before
returning, so a caller never receives a token that has not passed
validation.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from config.settings import Settings, get_logger, get_settings
from core.exceptions import PermissionEscalationError, TemporalEscalationError
from core.interfaces import TokenIssuer, TokenValidator
from core.models import PermissionToken, utc_now
from delegation.token_validator import CoreTokenValidator, resolve_narrowed_constraints

logger = get_logger(__name__)


class TokenManager(TokenIssuer):
    """Default implementation of ``core.interfaces.TokenIssuer``."""

    def __init__(
        self,
        *,
        validator: TokenValidator | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._validator: TokenValidator = validator or CoreTokenValidator(
            settings=self._settings
        )

    def issue_root_token(
        self,
        *,
        subject: str,
        allowed_actions: frozenset[str],
        allowed_resources: frozenset[str],
        constraints: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
        issuer: str = "pb-drift-root",
    ) -> PermissionToken:
        """Issue a new root token representing the originating purpose
        scope for a delegation chain."""

        issued_at = utc_now()
        ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else self._settings.default_token_ttl_seconds
        )
        if ttl <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl}")

        token = PermissionToken(
            issuer=issuer,
            subject=subject,
            allowed_actions=frozenset(allowed_actions),
            allowed_resources=frozenset(allowed_resources),
            constraints=dict(constraints or {}),
            issued_at=issued_at,
            expires_at=issued_at + timedelta(seconds=ttl),
            parent_token_id=None,
        )

        self._validator.validate_token(token, now=issued_at)
        logger.info(
            "issued root token",
            extra={"token_id": token.token_id, "subject": subject},
        )
        return token

    def attenuate(
        self,
        *,
        parent_token: PermissionToken,
        subject: str,
        requested_actions: frozenset[str],
        requested_resources: frozenset[str],
        requested_constraints: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
        issuer: str | None = None,
        now: datetime | None = None,
    ) -> PermissionToken:
        """Derive a narrower child token from ``parent_token``.

        Raises:
            core.exceptions.TokenError: if ``parent_token`` is invalid, or
                the requested actions/resources/constraints/validity
                window would exceed what ``parent_token`` grants. No
                token is constructed or returned on failure.
        """

        now = now or utc_now()
        self._validator.validate_token(parent_token, now=now)

        requested_actions_fs = frozenset(requested_actions)
        requested_resources_fs = frozenset(requested_resources)

        if not requested_actions_fs.issubset(parent_token.allowed_actions):
            raise PermissionEscalationError(
                "requested_actions is not a subset of the parent token's "
                "allowed_actions",
                details={
                    "excess_actions": sorted(
                        requested_actions_fs - parent_token.allowed_actions
                    ),
                    "parent_token_id": parent_token.token_id,
                },
            )
        if not requested_resources_fs.issubset(parent_token.allowed_resources):
            raise PermissionEscalationError(
                "requested_resources is not a subset of the parent "
                "token's allowed_resources",
                details={
                    "excess_resources": sorted(
                        requested_resources_fs - parent_token.allowed_resources
                    ),
                    "parent_token_id": parent_token.token_id,
                },
            )

        merged_constraints = resolve_narrowed_constraints(
            parent_token.constraints, requested_constraints or {}
        )

        ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else self._settings.default_token_ttl_seconds
        )
        if ttl <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl}")

        candidate_expires_at = now + timedelta(seconds=ttl)
        if candidate_expires_at > parent_token.expires_at:
            raise TemporalEscalationError(
                "requested ttl_seconds would cause the child token to "
                "outlive its parent token",
                details={
                    "candidate_expires_at": candidate_expires_at.isoformat(),
                    "parent_expires_at": parent_token.expires_at.isoformat(),
                },
            )

        child_token = PermissionToken(
            issuer=issuer or parent_token.subject,
            subject=subject,
            allowed_actions=requested_actions_fs,
            allowed_resources=requested_resources_fs,
            constraints=merged_constraints,
            issued_at=now,
            expires_at=candidate_expires_at,
            parent_token_id=parent_token.token_id,
        )

        # Defense in depth: independently re-prove the attenuation is
        # valid before this token is ever handed back to a caller.
        self._validator.validate_attenuation(parent_token, child_token)

        logger.info(
            "attenuated token",
            extra={
                "parent_token_id": parent_token.token_id,
                "child_token_id": child_token.token_id,
                "subject": subject,
            },
        )
        return child_token


__all__ = ["TokenManager"]