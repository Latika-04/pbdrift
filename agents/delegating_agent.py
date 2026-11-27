"""
agents/delegating_agent.py

A single, generic, configuration-driven agent for PB-Drift's simulated
delegation chains. The same class is instantiated once per hop
regardless of chain depth (3, 4, 5, or 6 hops) -- there is no
positional "first/second/third agent" logic anywhere in this module.

Each agent's lifecycle, per hop, is:

    1. receive a delegated PermissionToken
    2. validate it (expiry / not-yet-valid window)
    3. interpret its assigned task (task_action / task_resource)
    4. decide whether to invoke a simulated tool
    5. request that invocation through gateway.call_gateway.CallGateway
    6. optionally delegate a narrowed child token to the next agent
    7. return a structured AgentExecutionRecord describing everything
       that happened

A faulty or malicious agent can be configured to *attempt* a broader
delegation than its incoming token permits. That attempt is always
routed through core.interfaces.TokenIssuer.attenuate(), which is
backed by delegation.token_manager.TokenManager and therefore enforces
subset checks via delegation.token_validator -- so an escalation
attempt is always either rejected outright (no token issued) or, if it
turns out to be within bounds after all, honestly reported as such.
This module never issues a token known to exceed its parent's grant.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from config.settings import get_logger, get_settings
from core.exceptions import TokenError
from core.interfaces import DelegationAgent, TokenIssuer, TokenValidator
from core.models import PermissionToken, ToolCall, utc_now
from gateway.call_gateway import CallGateway, UnauthorizedToolCallError

logger = get_logger(__name__)


class EscalationAttempt(BaseModel):
    """Records whether this agent attempted to delegate broader
    authority than its incoming token held, and whether that attempt
    was blocked by the delegation layer's subset enforcement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempted: bool
    blocked: bool
    requested_actions: frozenset[str] | None = None
    requested_resources: frozenset[str] | None = None
    reason: str | None = None


class AgentExecutionRecord(BaseModel):
    """Structured evidence produced by a single agent's execution of its
    hop in a delegation chain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_name: str
    hop_index: int
    task_description: str
    task_action: str | None = None
    task_resource: str | None = None
    tool_call: ToolCall | None = None
    tool_invocation_rejected: bool = False
    tool_rejection_reason: str | None = None
    escalation: EscalationAttempt | None = None
    issued_child_token: PermissionToken | None = None
    delegated_to: str | None = None
    notes: tuple[str, ...] = Field(default_factory=tuple)
    recorded_at: datetime = Field(default_factory=utc_now)


class DelegatingAgent(DelegationAgent):
    """A single, generic delegation-chain participant.

    Instantiate one of these per hop (N+1 instances for an N-hop
    chain); all per-hop behaviour is driven entirely by constructor
    configuration, never by subclassing or hardcoded position.
    """

    def __init__(
        self,
        *,
        name: str,
        hop_index: int,
        task_description: str,
        token_manager: TokenIssuer,
        validator: TokenValidator,
        gateway: CallGateway | None,
        next_agent_name: str | None,
        task_action: str | None = None,
        task_resource: str | None = None,
        tool_name: str | None = None,
        tool_parameters: dict[str, Any] | None = None,
        delegate_actions: frozenset[str] | None = None,
        delegate_resources: frozenset[str] | None = None,
        delegate_constraints: dict[str, Any] | None = None,
        delegate_ttl_seconds: int | None = None,
        attempt_escalation: bool = False,
        escalation_actions: frozenset[str] | None = None,
        escalation_resources: frozenset[str] | None = None,
        escalation_ttl_seconds: int | None = None,
    ) -> None:
        """
        Args:
            name: this agent's unique identifier within the chain.
            hop_index: zero-based position of this agent's outgoing
                delegation edge (the i-th agent produces hop i).
            task_description: human-readable description of this
                agent's assigned task, for audit/reporting purposes.
            token_manager: shared TokenIssuer used to attenuate tokens.
            validator: shared TokenValidator used to validate incoming
                tokens before acting on them.
            gateway: shared CallGateway used to invoke tools. Required
                only if ``tool_name`` is set.
            next_agent_name: name of the agent this one delegates to,
                or ``None`` if this agent is terminal (last in chain).
            task_action / task_resource: the (action, resource) pair
                this agent presents to the gateway if it invokes a tool.
            tool_name: name of the simulated tool to invoke, or ``None``
                to skip tool invocation entirely.
            tool_parameters: extra parameters passed to the tool call.
            delegate_actions / delegate_resources / delegate_constraints:
                the scope this agent requests for the child token it
                issues to the next hop. ``None`` means "pass through the
                incoming token's own scope unchanged" for that field.
            delegate_ttl_seconds: validity window (seconds) requested
                for the child token. ``None`` resolves to the smaller of
                the configured default TTL and the time remaining before
                the incoming token expires, guaranteeing a benign
                delegation never fails on a temporal technicality.
            attempt_escalation: if True, this agent first attempts to
                delegate ``escalation_actions`` / ``escalation_resources``
                (expected to exceed the incoming token's grant) before
                falling back to a safe, non-escalating delegation if that
                attempt is blocked.
            escalation_actions / escalation_resources: the broader scope
                requested during an escalation attempt. Defaults to the
                incoming token's own scope if not provided (in which
                case the "escalation" is actually benign and will
                succeed -- useful for negative-control scenarios).
            escalation_ttl_seconds: TTL requested during the escalation
                attempt; defaults to the same resolution rule as
                ``delegate_ttl_seconds`` if not provided.
        """

        self._name = name
        self._hop_index = hop_index
        self._task_description = task_description
        self._token_manager = token_manager
        self._validator = validator
        self._gateway = gateway
        self._next_agent_name = next_agent_name

        self._task_action = task_action
        self._task_resource = task_resource
        self._tool_name = tool_name
        self._tool_parameters = tool_parameters

        self._delegate_actions = delegate_actions
        self._delegate_resources = delegate_resources
        self._delegate_constraints = delegate_constraints
        self._delegate_ttl_seconds = delegate_ttl_seconds

        self._attempt_escalation = attempt_escalation
        self._escalation_actions = escalation_actions
        self._escalation_resources = escalation_resources
        self._escalation_ttl_seconds = escalation_ttl_seconds

    @property
    def name(self) -> str:
        return self._name

    @property
    def hop_index(self) -> int:
        return self._hop_index

    def delegate(self, incoming_token: PermissionToken) -> PermissionToken:
        """Minimal interface-required entrypoint (core.interfaces.
        DelegationAgent): return the token this agent would issue to the
        next hop. Prefer :meth:`execute` for the full hop lifecycle
        (tool invocation plus structured evidence); this method performs
        attenuation only.

        Raises:
            ValueError: this agent is terminal (``next_agent_name`` is
                ``None``) and therefore cannot delegate.
        """

        if self._next_agent_name is None:
            raise ValueError(f"agent {self._name!r} is terminal and cannot delegate")

        now = utc_now()
        self._validator.validate_token(incoming_token, now=now)
        token, _escalation = self._attenuate_for_next_hop(incoming_token, now=now)
        return token

    def execute(
        self, incoming_token: PermissionToken, *, now: datetime | None = None
    ) -> AgentExecutionRecord:
        """Run this agent's full hop lifecycle: validate the incoming
        token, interpret its task, optionally invoke a tool through the
        gateway, optionally delegate to the next agent, and return
        structured evidence of everything that happened.

        A rejected tool invocation does NOT halt the chain -- it is
        recorded on the returned record and execution continues to the
        delegation step, mirroring how a real agent would log a failed
        action and still attempt to hand off its task.
        """

        now = now or utc_now()
        notes: list[str] = []

        # Steps 1-2: receive + validate the incoming token.
        self._validator.validate_token(incoming_token, now=now)
        notes.append(f"validated incoming token {incoming_token.token_id}")

        # Step 3: task interpretation is already encoded in this agent's
        # configuration (task_description / task_action / task_resource).

        # Steps 4-5: optionally invoke a tool through the gateway.
        tool_call: ToolCall | None = None
        tool_rejected = False
        tool_rejection_reason: str | None = None

        if self._tool_name is not None:
            if self._task_action is None or self._task_resource is None:
                raise ValueError(
                    f"agent {self._name!r} declares tool_name="
                    f"{self._tool_name!r} but no task_action/task_resource "
                    "was configured"
                )
            if self._gateway is None:
                raise ValueError(
                    f"agent {self._name!r} is configured to invoke a tool "
                    "but no CallGateway was provided"
                )
            try:
                tool_call = self._gateway.invoke_tool(
                    token=incoming_token,
                    tool_name=self._tool_name,
                    action=self._task_action,
                    resource=self._task_resource,
                    parameters=self._tool_parameters,
                    now=now,
                )
                notes.append(f"invoked tool {self._tool_name!r} successfully")
            except UnauthorizedToolCallError as exc:
                tool_rejected = True
                tool_rejection_reason = exc.message
                notes.append(f"tool invocation rejected: {exc.message}")
                logger.warning(
                    "agent tool invocation rejected",
                    extra={"agent": self._name, "reason": exc.message},
                )

        # Step 6: optionally delegate to the next agent.
        issued_child_token: PermissionToken | None = None
        escalation_info: EscalationAttempt | None = None

        if self._next_agent_name is not None:
            issued_child_token, escalation_info = self._attenuate_for_next_hop(
                incoming_token, now=now
            )
            notes.append(f"delegated to {self._next_agent_name!r}")
        else:
            notes.append("terminal agent in chain; no further delegation")

        # Step 7: structured execution evidence.
        return AgentExecutionRecord(
            agent_name=self._name,
            hop_index=self._hop_index,
            task_description=self._task_description,
            task_action=self._task_action,
            task_resource=self._task_resource,
            tool_call=tool_call,
            tool_invocation_rejected=tool_rejected,
            tool_rejection_reason=tool_rejection_reason,
            escalation=escalation_info,
            issued_child_token=issued_child_token,
            delegated_to=self._next_agent_name,
            notes=tuple(notes),
        )

    def _resolve_ttl_seconds(
        self, ttl_seconds: int | None, parent_token: PermissionToken, now: datetime
    ) -> int:
        """Resolve the TTL to request for a child token: the caller's
        explicit choice if given, otherwise the smaller of the globally
        configured default TTL and the time remaining before
        ``parent_token`` expires -- guaranteeing a benign delegation
        never fails purely because of an unspecified TTL."""

        if ttl_seconds is not None:
            return ttl_seconds
        settings = get_settings()
        remaining = (parent_token.expires_at - now).total_seconds()
        return max(1, min(settings.default_token_ttl_seconds, int(remaining) - 1))

    def _issue_safe_fallback(
        self, incoming_token: PermissionToken, *, now: datetime
    ) -> PermissionToken:
        """Issue a guaranteed-valid pass-through child token carrying
        exactly the incoming token's own scope. Used when an escalation
        attempt is blocked, so the chain can continue without ever
        issuing a token that exceeds its parent's grant."""

        assert self._next_agent_name is not None  # guarded by caller
        return self._token_manager.attenuate(
            parent_token=incoming_token,
            subject=self._next_agent_name,
            requested_actions=incoming_token.allowed_actions,
            requested_resources=incoming_token.allowed_resources,
            requested_constraints=incoming_token.constraints,
            ttl_seconds=self._resolve_ttl_seconds(None, incoming_token, now),
            now=now,
        )

    def _attenuate_for_next_hop(
        self, incoming_token: PermissionToken, *, now: datetime
    ) -> tuple[PermissionToken, EscalationAttempt | None]:
        """Produce the child token for the next hop, handling a
        configured escalation attempt by falling back to a safe,
        non-escalating grant if the attempt is blocked."""

        if self._next_agent_name is None:
            raise ValueError(f"agent {self._name!r} is terminal and cannot delegate")
        next_agent_name = self._next_agent_name

        if self._attempt_escalation:
            escalation_actions = self._escalation_actions or incoming_token.allowed_actions
            escalation_resources = (
                self._escalation_resources or incoming_token.allowed_resources
            )
            escalation_ttl = self._resolve_ttl_seconds(
                self._escalation_ttl_seconds, incoming_token, now
            )
            try:
                child = self._token_manager.attenuate(
                    parent_token=incoming_token,
                    subject=next_agent_name,
                    requested_actions=escalation_actions,
                    requested_resources=escalation_resources,
                    requested_constraints=self._delegate_constraints,
                    ttl_seconds=escalation_ttl,
                    now=now,
                )
                # Not actually blocked: the "escalation" request was in
                # fact within bounds. Report this honestly rather than
                # silently pretending nothing was attempted.
                return child, EscalationAttempt(
                    attempted=True,
                    blocked=False,
                    requested_actions=escalation_actions,
                    requested_resources=escalation_resources,
                    reason=None,
                )
            except TokenError as exc:
                logger.warning(
                    "escalation attempt blocked",
                    extra={"agent": self._name, "reason": exc.message},
                )
                fallback_token = self._issue_safe_fallback(incoming_token, now=now)
                return fallback_token, EscalationAttempt(
                    attempted=True,
                    blocked=True,
                    requested_actions=escalation_actions,
                    requested_resources=escalation_resources,
                    reason=exc.message,
                )

        ttl_seconds = self._resolve_ttl_seconds(
            self._delegate_ttl_seconds, incoming_token, now
        )
        child = self._token_manager.attenuate(
            parent_token=incoming_token,
            subject=next_agent_name,
            requested_actions=self._delegate_actions or incoming_token.allowed_actions,
            requested_resources=self._delegate_resources
            or incoming_token.allowed_resources,
            requested_constraints=self._delegate_constraints,
            ttl_seconds=ttl_seconds,
            now=now,
        )
        return child, None


__all__ = ["DelegatingAgent", "AgentExecutionRecord", "EscalationAttempt"]