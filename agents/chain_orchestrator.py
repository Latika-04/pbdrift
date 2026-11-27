"""
agents/chain_orchestrator.py

Dynamically constructs and executes a simulated delegation chain of
configurable depth (3, 4, 5, or 6 hops, per core.models.ChainConfig's
bounds). No individual agent is hardcoded: the orchestrator builds
exactly ``chain_config.agent_count`` DelegatingAgent instances from a
caller-supplied sequence of AgentBlueprint configurations and wires
them into a chain by name.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agents.delegating_agent import AgentExecutionRecord, DelegatingAgent
from config.settings import Settings, get_logger, get_settings
from core.exceptions import ChainConfigurationError
from core.interfaces import TokenIssuer, TokenValidator
from core.models import ChainConfig, DelegationHop, PermissionToken, utc_now
from delegation.token_manager import TokenManager
from delegation.token_validator import CoreTokenValidator
from gateway.call_gateway import CallGateway, GatewayAuditEntry
from simulated_tools.tool_registry import ToolRegistry

logger = get_logger(__name__)


class AgentBlueprint(BaseModel):
    """Declarative configuration for a single agent within a delegation
    chain, consumed by ChainOrchestrator.build_agents / run_chain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1)
    task_description: str = Field(..., min_length=1)
    task_action: str | None = None
    task_resource: str | None = None
    tool_name: str | None = None
    tool_parameters: dict[str, Any] = Field(default_factory=dict)
    delegate_actions: frozenset[str] | None = None
    delegate_resources: frozenset[str] | None = None
    delegate_constraints: dict[str, Any] | None = None
    delegate_ttl_seconds: int | None = None
    attempt_escalation: bool = False
    escalation_actions: frozenset[str] | None = None
    escalation_resources: frozenset[str] | None = None
    escalation_ttl_seconds: int | None = None


class ChainExecutionTrace(BaseModel):
    """The complete, structured hop-by-hop record of one delegation
    chain's execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chain_id: str
    hop_count: int
    root_token: PermissionToken
    hops: tuple[DelegationHop, ...]
    agent_records: tuple[AgentExecutionRecord, ...]
    gateway_audit_entries: tuple[GatewayAuditEntry, ...] = Field(default_factory=tuple)
    generated_at: datetime = Field(default_factory=utc_now)


def default_blueprints_for_chain(
    chain_config: ChainConfig,
    *,
    task_action: str | None = None,
    task_resource: str | None = None,
    tool_name: str | None = None,
) -> list[AgentBlueprint]:
    """Build a minimal, fully-benign set of AgentBlueprints spanning
    ``chain_config.agent_count`` agents. Every agent passes through the
    full root scope unchanged (no narrowing, no escalation attempts) --
    useful for quick smoke tests and demonstrations.

    If ``tool_name`` is supplied, ``task_action`` and ``task_resource``
    must also be supplied explicitly (matching that tool's canonical
    action), since they cannot be safely inferred from an arbitrary
    root scope.
    """

    if tool_name is not None and (task_action is None or task_resource is None):
        raise ValueError(
            "tool_name was supplied but task_action/task_resource were "
            "not; both must be provided explicitly so the mock tool's "
            "canonical action can be matched"
        )

    return [
        AgentBlueprint(
            name=f"agent_{index}",
            task_description=f"hop {index} of chain {chain_config.chain_id}",
            task_action=task_action,
            task_resource=task_resource,
            tool_name=tool_name,
        )
        for index in range(chain_config.agent_count)
    ]


class ChainOrchestrator:
    """Builds and executes a variable-length simulated delegation chain.

    Shares a single TokenIssuer, TokenValidator, and CallGateway across
    every agent it constructs for a given chain, so all authorization
    decisions within that chain are made consistently.
    """

    def __init__(
        self,
        *,
        token_manager: TokenIssuer | None = None,
        validator: TokenValidator | None = None,
        gateway: CallGateway | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._validator: TokenValidator = validator or CoreTokenValidator(
            settings=self._settings
        )
        self._token_manager: TokenIssuer = token_manager or TokenManager(
            validator=self._validator, settings=self._settings
        )
        self._gateway = gateway or CallGateway(
            tool_registry=ToolRegistry(), validator=self._validator, settings=self._settings
        )

    @property
    def gateway(self) -> CallGateway:
        return self._gateway

    def build_agents(
        self, blueprints: Sequence[AgentBlueprint]
    ) -> list[DelegatingAgent]:
        """Construct one DelegatingAgent per blueprint, wiring each
        agent's ``next_agent_name`` to the following blueprint's name
        (the last agent is terminal)."""

        agents: list[DelegatingAgent] = []
        for index, blueprint in enumerate(blueprints):
            next_agent_name = (
                blueprints[index + 1].name if index + 1 < len(blueprints) else None
            )
            agents.append(
                DelegatingAgent(
                    name=blueprint.name,
                    hop_index=index,
                    task_description=blueprint.task_description,
                    token_manager=self._token_manager,
                    validator=self._validator,
                    gateway=self._gateway,
                    next_agent_name=next_agent_name,
                    task_action=blueprint.task_action,
                    task_resource=blueprint.task_resource,
                    tool_name=blueprint.tool_name,
                    tool_parameters=blueprint.tool_parameters,
                    delegate_actions=blueprint.delegate_actions,
                    delegate_resources=blueprint.delegate_resources,
                    delegate_constraints=blueprint.delegate_constraints,
                    delegate_ttl_seconds=blueprint.delegate_ttl_seconds,
                    attempt_escalation=blueprint.attempt_escalation,
                    escalation_actions=blueprint.escalation_actions,
                    escalation_resources=blueprint.escalation_resources,
                    escalation_ttl_seconds=blueprint.escalation_ttl_seconds,
                )
            )
        return agents

    def run_chain(
        self,
        *,
        chain_config: ChainConfig,
        blueprints: Sequence[AgentBlueprint],
        now: datetime | None = None,
    ) -> ChainExecutionTrace:
        """Issue a root token from ``chain_config`` and run it through
        every agent built from ``blueprints`` in sequence, producing a
        complete hop-by-hop execution trace.

        A single ``now`` timestamp is used for the entire chain run
        (defaulting to the current UTC time if not given), keeping an
        experiment's hop timestamps internally consistent and
        reproducible.

        Raises:
            core.exceptions.ChainConfigurationError: ``len(blueprints)``
                does not equal ``chain_config.agent_count``.
        """

        if len(blueprints) != chain_config.agent_count:
            raise ChainConfigurationError(
                "blueprint count does not match chain_config.agent_count",
                details={
                    "blueprint_count": len(blueprints),
                    "expected_agent_count": chain_config.agent_count,
                    "hop_count": chain_config.hop_count,
                },
            )

        now = now or utc_now()
        agents = self.build_agents(blueprints)

        root_token = self._token_manager.issue_root_token(
            subject=chain_config.root_subject,
            allowed_actions=chain_config.root_actions,
            allowed_resources=chain_config.root_resources,
            constraints=chain_config.root_constraints,
            issuer=f"orchestrator::{chain_config.chain_id}",
        )

        audit_log_start = len(self._gateway.audit_log)
        hops: list[DelegationHop] = []
        agent_records: list[AgentExecutionRecord] = []
        current_token = root_token

        for agent in agents:
            record = agent.execute(current_token, now=now)
            agent_records.append(record)

            if record.issued_child_token is not None:
                assert record.delegated_to is not None
                hop = DelegationHop(
                    hop_index=record.hop_index,
                    source_agent=agent.name,
                    target_agent=record.delegated_to,
                    parent_token=current_token,
                    child_token=record.issued_child_token,
                    tool_call=record.tool_call,
                    created_at=now,
                )
                hops.append(hop)
                current_token = record.issued_child_token
            else:
                break  # terminal agent reached; chain is complete

        # Defense-in-depth: re-validate the full produced token sequence
        # (root + every issued child token, in order) as one chain,
        # catching any inconsistency the per-hop checks might have missed.
        full_token_sequence = [root_token] + [hop.child_token for hop in hops]
        self._validator.validate_chain(full_token_sequence)

        logger.info(
            "chain execution complete",
            extra={
                "chain_id": chain_config.chain_id,
                "hop_count": chain_config.hop_count,
                "hops_executed": len(hops),
            },
        )

        return ChainExecutionTrace(
            chain_id=chain_config.chain_id,
            hop_count=chain_config.hop_count,
            root_token=root_token,
            hops=tuple(hops),
            agent_records=tuple(agent_records),
            gateway_audit_entries=self._gateway.audit_log[audit_log_start:],
        )


__all__ = [
    "AgentBlueprint",
    "ChainExecutionTrace",
    "ChainOrchestrator",
    "default_blueprints_for_chain",
]