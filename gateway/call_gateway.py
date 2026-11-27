"""
gateway/call_gateway.py

The sole trusted boundary through which simulated tool invocations are
authorized and executed in PB-Drift. No agent or orchestrator component
should call a simulated_tools.ToolExecutor directly: every tool call
must pass through CallGateway.invoke_tool(), which validates the
presenting token's validity window and effective permission scope
before dispatch, and records every attempt -- authorized or rejected --
to an in-memory audit log.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from config.settings import Settings, get_logger, get_settings
from core.exceptions import PBDriftError, TokenError
from core.interfaces import TokenValidator
from core.models import PermissionToken, ToolCall, utc_now
from delegation.token_validator import CoreTokenValidator
from simulated_tools.tool_registry import ToolNotRegisteredError, ToolRegistry

logger = get_logger(__name__)

_WILDCARD = "*"


class UnauthorizedToolCallError(PBDriftError):
    """Raised when a requested tool invocation falls outside the
    presenting token's validity window or effective permission scope.
    No underlying tool is ever invoked when this is raised."""


class GatewayAuditEntry(BaseModel):
    """One record in CallGateway's audit log, covering both authorized
    and rejected tool-invocation attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    token_id: str
    tool_name: str
    action: str
    resource: str
    authorized: bool
    reason: str | None = None
    call_id: str | None = None
    recorded_at: datetime = Field(default_factory=utc_now)


class CallGateway:
    """Authorizes and dispatches simulated tool invocations.

    A call is permitted only if, at the moment of invocation:

    1. the presenting token passes ``TokenValidator.validate_token``
       (not expired, not presented before ``issued_at``); and
    2. ``action`` is a member of the token's ``allowed_actions`` (or the
       token declares the wildcard ``"*"``); and
    3. ``resource`` is a member of the token's ``allowed_resources`` (or
       the token declares the wildcard ``"*"``).

    Any failure is recorded in the audit log and raised as
    ``UnauthorizedToolCallError``; the underlying tool is never invoked
    in that case.
    """

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry | None = None,
        validator: TokenValidator | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._validator: TokenValidator = validator or CoreTokenValidator(
            settings=self._settings
        )
        self._tool_registry = tool_registry or ToolRegistry()
        self._audit_log: list[GatewayAuditEntry] = []

    @property
    def audit_log(self) -> tuple[GatewayAuditEntry, ...]:
        """Every recorded invocation attempt, in chronological order."""
        return tuple(self._audit_log)

    @property
    def rejected_attempts(self) -> tuple[GatewayAuditEntry, ...]:
        """Only the invocation attempts that were rejected."""
        return tuple(entry for entry in self._audit_log if not entry.authorized)

    def _is_authorized(
        self, token: PermissionToken, *, action: str, resource: str
    ) -> str | None:
        """Return ``None`` if the (action, resource) pair falls within
        ``token``'s effective scope, else a human-readable rejection
        reason string."""

        if action not in token.allowed_actions and _WILDCARD not in token.allowed_actions:
            return (
                f"action {action!r} is not within the token's "
                f"allowed_actions {sorted(token.allowed_actions)}"
            )
        if (
            resource not in token.allowed_resources
            and _WILDCARD not in token.allowed_resources
        ):
            return (
                f"resource {resource!r} is not within the token's "
                f"allowed_resources {sorted(token.allowed_resources)}"
            )
        return None

    def invoke_tool(
        self,
        *,
        token: PermissionToken,
        tool_name: str,
        action: str,
        resource: str,
        parameters: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ToolCall:
        """Authorize and, if permitted, execute a simulated tool call.

        Raises:
            UnauthorizedToolCallError: the token is outside its validity
                window, or lacks the required action/resource scope.
            simulated_tools.tool_registry.ToolNotRegisteredError:
                ``tool_name`` has no registered implementation.
        """

        now = now or utc_now()

        try:
            self._validator.validate_token(token, now=now)
        except TokenError as exc:
            self._record(
                token, tool_name, action, resource, authorized=False, reason=exc.message
            )
            raise UnauthorizedToolCallError(
                "token failed validity-window validation",
                details={"token_id": token.token_id, "reason": exc.message},
            ) from exc

        rejection_reason = self._is_authorized(token, action=action, resource=resource)
        if rejection_reason is not None:
            self._record(
                token,
                tool_name,
                action,
                resource,
                authorized=False,
                reason=rejection_reason,
            )
            raise UnauthorizedToolCallError(
                rejection_reason,
                details={
                    "token_id": token.token_id,
                    "tool_name": tool_name,
                    "action": action,
                    "resource": resource,
                },
            )

        try:
            executor = self._tool_registry.get(tool_name)
        except ToolNotRegisteredError as exc:
            self._record(
                token, tool_name, action, resource, authorized=False, reason=exc.message
            )
            raise

        call = executor.invoke(
            token=token, action=action, resource=resource, parameters=parameters
        )
        self._record(
            token, tool_name, action, resource, authorized=True, call_id=call.call_id
        )
        logger.info(
            "authorized tool invocation",
            extra={"tool_name": tool_name, "resource": resource, "token_id": token.token_id},
        )
        return call

    def _record(
        self,
        token: PermissionToken,
        tool_name: str,
        action: str,
        resource: str,
        *,
        authorized: bool,
        reason: str | None = None,
        call_id: str | None = None,
    ) -> None:
        entry = GatewayAuditEntry(
            token_id=token.token_id,
            tool_name=tool_name,
            action=action,
            resource=resource,
            authorized=authorized,
            reason=reason,
            call_id=call_id,
        )
        self._audit_log.append(entry)
        if not authorized:
            logger.warning(
                "rejected tool invocation",
                extra={
                    "tool_name": tool_name,
                    "resource": resource,
                    "token_id": token.token_id,
                    "reason": reason,
                },
            )


__all__ = ["CallGateway", "GatewayAuditEntry", "UnauthorizedToolCallError"]