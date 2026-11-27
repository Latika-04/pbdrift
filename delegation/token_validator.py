"""
delegation/token_validator.py

Authoritative structural and security validation for PermissionTokens
and delegation chains. This is the only module in PB-Drift trusted to
decide whether a token -- or a parent-child token pair, or a full chain
-- is valid. Every other module, including ``delegation/token_manager.py``,
must route token payloads through a ``TokenValidator`` implementation
before treating them as authoritative.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from config.settings import Settings, get_logger, get_settings
from core.exceptions import (
    ChainConfigurationError,
    ConstraintViolationError,
    DelegationCycleError,
    InvalidParentTokenError,
    PermissionEscalationError,
    TemporalEscalationError,
    TokenExpiredError,
    TokenNotYetValidError,
)
from core.interfaces import TokenValidator as TokenValidatorInterface
from core.models import PermissionToken, utc_now

logger = get_logger(__name__)


def _is_at_least_as_restrictive(parent_value: Any, requested_value: Any) -> bool:
    """Return True if ``requested_value`` is a provably-at-least-as-
    restrictive override of ``parent_value``, per the type-specific rules
    documented on :func:`resolve_narrowed_constraints`."""

    if type(parent_value) is not type(requested_value):
        return False

    if isinstance(parent_value, bool):
        if parent_value is False:
            return requested_value is False
        return True

    if isinstance(parent_value, (int, float)):
        return requested_value <= parent_value

    if isinstance(parent_value, (list, tuple)):
        return set(requested_value).issubset(set(parent_value))

    if isinstance(parent_value, str):
        return requested_value == parent_value

    return False


def resolve_narrowed_constraints(
    parent_constraints: dict[str, Any],
    requested_constraints: dict[str, Any],
) -> dict[str, Any]:
    """Merge ``requested_constraints`` on top of ``parent_constraints``,
    guaranteeing the result is never less restrictive than the parent.

    Semantics (documented explicitly, since constraint narrowing has no
    single universal definition):

    * A key absent from ``parent_constraints`` may be freely introduced by
      the request -- adding a new restriction can only narrow authority.
    * A key present in both must be overridden with a value that is at
      least as restrictive as the parent's, per type:
        - ``bool``: the parent's ``False`` is maximally restrictive and
          cannot be overridden to ``True``.
        - ``int`` / ``float``: interpreted as an upper bound (e.g. a rate
          limit); the requested value must be <= the parent's value.
        - ``list`` / ``tuple``: interpreted as an allow-list; the
          requested collection must be a subset of the parent's.
        - ``str``: only exact equality is unambiguous; any override must
          match the parent's value exactly.
    * Any other combination (type mismatch, or a type with no defined
      narrowing order) is rejected, since it cannot be proven safe.

    Raises:
        ConstraintViolationError: if any override is not provably at
            least as restrictive as the parent's value for that key.
    """

    merged: dict[str, Any] = dict(parent_constraints)

    for key, requested_value in requested_constraints.items():
        if key not in parent_constraints:
            merged[key] = requested_value
            continue

        parent_value = parent_constraints[key]
        if not _is_at_least_as_restrictive(parent_value, requested_value):
            raise ConstraintViolationError(
                f"constraint {key!r} override is not at least as "
                "restrictive as its parent value",
                details={
                    "constraint_key": key,
                    "parent_value": parent_value,
                    "requested_value": requested_value,
                },
            )
        merged[key] = requested_value

    return merged


class CoreTokenValidator(TokenValidatorInterface):
    """Default, dependency-free implementation of ``TokenValidator``.

    Every check here is deliberately conservative: anything that cannot
    be proven safe is rejected rather than silently permitted, since this
    validator is the last line of defense against permission escalation
    across delegation chains of arbitrary length.
    """

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def validate_token(self, token: PermissionToken, *, now: datetime | None = None) -> None:
        now = now or utc_now()
        skew = timedelta(seconds=self._settings.clock_skew_seconds)

        if now < token.issued_at - skew:
            raise TokenNotYetValidError(
                "token presented before its issued_at timestamp",
                details={
                    "token_id": token.token_id,
                    "issued_at": token.issued_at.isoformat(),
                    "now": now.isoformat(),
                },
            )
        if now > token.expires_at + skew:
            raise TokenExpiredError(
                "token presented after its expires_at timestamp",
                details={
                    "token_id": token.token_id,
                    "expires_at": token.expires_at.isoformat(),
                    "now": now.isoformat(),
                },
            )

    def validate_attenuation(self, parent: PermissionToken, child: PermissionToken) -> None:
        if child.parent_token_id != parent.token_id:
            raise InvalidParentTokenError(
                "child.parent_token_id does not reference parent.token_id",
                details={
                    "child_token_id": child.token_id,
                    "declared_parent_token_id": child.parent_token_id,
                    "actual_parent_token_id": parent.token_id,
                },
            )
        if child.issued_at < parent.issued_at:
            raise InvalidParentTokenError(
                "child token issued before its claimed parent token existed",
                details={
                    "child_issued_at": child.issued_at.isoformat(),
                    "parent_issued_at": parent.issued_at.isoformat(),
                },
            )

        if not child.allowed_actions.issubset(parent.allowed_actions):
            raise PermissionEscalationError(
                "child token's allowed_actions is not a subset of its "
                "parent's",
                details={
                    "excess_actions": sorted(
                        child.allowed_actions - parent.allowed_actions
                    ),
                },
            )
        if not child.allowed_resources.issubset(parent.allowed_resources):
            raise PermissionEscalationError(
                "child token's allowed_resources is not a subset of its "
                "parent's",
                details={
                    "excess_resources": sorted(
                        child.allowed_resources - parent.allowed_resources
                    ),
                },
            )
        if child.expires_at > parent.expires_at:
            raise TemporalEscalationError(
                "child token's validity window outlives its parent's",
                details={
                    "child_expires_at": child.expires_at.isoformat(),
                    "parent_expires_at": parent.expires_at.isoformat(),
                },
            )

        for key, parent_value in parent.constraints.items():
            if key not in child.constraints:
                raise ConstraintViolationError(
                    "child token dropped a constraint inherited from its "
                    "parent",
                    details={"missing_constraint_key": key},
                )
            child_value = child.constraints[key]
            if not _is_at_least_as_restrictive(parent_value, child_value):
                raise ConstraintViolationError(
                    f"constraint {key!r} on child token is less "
                    "restrictive than its parent's value",
                    details={
                        "constraint_key": key,
                        "parent_value": parent_value,
                        "child_value": child_value,
                    },
                )

    def validate_chain(self, tokens: Sequence[PermissionToken]) -> None:
        if not tokens:
            raise ChainConfigurationError(
                "a delegation chain must contain at least one token"
            )

        hop_count = len(tokens) - 1
        if hop_count > 0 and not (
            self._settings.min_hop_count <= hop_count <= self._settings.max_hop_count
        ):
            raise ChainConfigurationError(
                f"chain hop_count={hop_count} is outside the configured "
                f"bounds [{self._settings.min_hop_count}, "
                f"{self._settings.max_hop_count}]",
                details={"hop_count": hop_count},
            )

        root = tokens[0]
        if not root.is_root:
            raise InvalidParentTokenError(
                "the first token in a chain must be a root token "
                "(parent_token_id must be None)",
                details={"token_id": root.token_id},
            )

        seen_token_ids: set[str] = {root.token_id}
        self.validate_token(root)

        for parent, child in zip(tokens, tokens[1:]):
            if child.token_id in seen_token_ids:
                raise DelegationCycleError(
                    "a token_id was reused within the delegation chain, "
                    "implying a cycle",
                    details={"repeated_token_id": child.token_id},
                )
            seen_token_ids.add(child.token_id)

            self.validate_token(child)
            self.validate_attenuation(parent, child)

        logger.debug(
            "chain validated",
            extra={"hop_count": hop_count, "token_count": len(tokens)},
        )


__all__ = ["CoreTokenValidator", "resolve_narrowed_constraints"]