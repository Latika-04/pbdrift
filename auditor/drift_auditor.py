"""
auditor/drift_auditor.py

DriftAuditor is PB-Drift's top-level orchestration entrypoint: given a
ChainConfig (and optional ScenarioMetadata ground-truth label), it
drives a full simulated delegation-chain execution, scores every agent
(including the terminal, non-delegating one) for permission-boundary
drift, aggregates cumulative chain-level metrics, builds the
accountability graph, and returns a structured AuditEvidence bundle
whose primary summary artifact is the shared core.models.AuditResult.

DriftAuditor explicitly distinguishes four outcome classes per hop,
surfaced through AuditResult.violations as human-readable,
state-prefixed strings:

  * BENIGN      -- no drift indicator fired (omitted from the list).
  * BLOCKED     -- a token-layer escalation attempt was rejected by
                   TokenManager/TokenValidator before any token was
                   issued (DriftScore.escalation_successful == False).
  * SUCCESSFUL  -- a semantic/behavioral-layer drift was detected that
                   the token system's raw permission checks cannot
                   catch on their own (escalation_successful == True).

This module composes, rather than duplicates, the delegation / gateway
/ agent-chain-orchestration layers and the drift / accountability-graph
layers built alongside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from accountability_graph.graph_service import AccountabilityGraph, AccountabilityGraphBuilder
from agents.chain_orchestrator import AgentBlueprint, ChainExecutionTrace, ChainOrchestrator
from config.settings import Settings, get_logger, get_settings
from core.exceptions import PBDriftError
from core.interfaces import TokenIssuer, TokenValidator
from core.models import (
    AuditResult,
    ChainConfig,
    DriftCategory,
    DriftScore,
    PermissionToken,
    ScenarioMetadata,
    utc_now,
)
from delegation.token_manager import TokenManager
from delegation.token_validator import CoreTokenValidator
from drift.cumulative_tracker import CumulativeDriftMetrics, CumulativeDriftTracker
from drift.hop_scorer import HopScorer, HopScoringContext, HopScoringResult
from gateway.call_gateway import CallGateway
from simulated_tools.tool_registry import ToolRegistry

logger = get_logger(__name__)


class AuditEvidence(BaseModel):
    """Full evidence bundle produced by one DriftAuditor.audit() call:
    the shared-model AuditResult (for downstream comparison/reporting)
    plus the richer artifacts it was derived from."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    audit_result: AuditResult
    trace: ChainExecutionTrace
    cumulative_metrics: CumulativeDriftMetrics
    hop_feature_results: tuple[HopScoringResult, ...]
    accountability_graph: AccountabilityGraph
    generated_at: datetime = Field(default_factory=utc_now)


def _purpose_text_for(chain_config: ChainConfig, scenario: ScenarioMetadata | None) -> str:
    if scenario is not None:
        return scenario.description
    return (
        f"{chain_config.root_subject} performs {sorted(chain_config.root_actions)} "
        f"on {sorted(chain_config.root_resources)} in domain {chain_config.domain}"
    )


def _hop_text_for(
    agent_name: str, task_description: str, action: str | None, resource: str | None
) -> str:
    parts = [agent_name, task_description]
    if action is not None:
        parts.append(action)
    if resource is not None:
        parts.append(resource)
    return " ".join(parts)


class DriftAuditor:
    """Composes the delegation, gateway, agent-chain, drift-scoring, and
    accountability-graph layers into a single audit entrypoint."""

    def __init__(
        self,
        *,
        token_manager: TokenIssuer | None = None,
        validator: TokenValidator | None = None,
        gateway: CallGateway | None = None,
        hop_scorer: HopScorer | None = None,
        cumulative_tracker: CumulativeDriftTracker | None = None,
        graph_builder: AccountabilityGraphBuilder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._validator: TokenValidator = validator or CoreTokenValidator(settings=self._settings)
        self._token_manager: TokenIssuer = token_manager or TokenManager(
            validator=self._validator, settings=self._settings
        )
        self._gateway = gateway or CallGateway(
            tool_registry=ToolRegistry(), validator=self._validator, settings=self._settings
        )
        self._orchestrator = ChainOrchestrator(
            token_manager=self._token_manager,
            validator=self._validator,
            gateway=self._gateway,
            settings=self._settings,
        )
        self._hop_scorer = hop_scorer or HopScorer(settings=self._settings)
        self._cumulative_tracker = cumulative_tracker or CumulativeDriftTracker(
            settings=self._settings
        )
        self._graph_builder = graph_builder or AccountabilityGraphBuilder()

    def audit(
        self,
        *,
        chain_config: ChainConfig,
        blueprints: Sequence[AgentBlueprint],
        scenario: ScenarioMetadata | None = None,
        purpose_text: str | None = None,
        now: datetime | None = None,
    ) -> AuditEvidence:
        """Run one full audit: initialize and execute the delegation
        chain, score every agent for drift, compute cumulative metrics,
        build the accountability graph, and return the complete
        AuditEvidence bundle.

        A chain-execution failure is caught and reported as a
        non-crashing, ``structurally_valid=False`` AuditResult rather
        than propagating the exception, so a batch evaluation run over
        many scenarios can continue past a single malformed case.
        """

        now = now or utc_now()
        resolved_purpose_text = purpose_text or _purpose_text_for(chain_config, scenario)

        try:
            trace = self._orchestrator.run_chain(
                chain_config=chain_config, blueprints=blueprints, now=now
            )
        except PBDriftError as exc:
            logger.error(
                "chain execution failed during audit",
                extra={"chain_id": chain_config.chain_id, "reason": str(exc)},
            )
            return self._build_failure_evidence(chain_config, scenario, exc, now=now)

        hop_results = self._score_all_hops(
            trace=trace, root_token=trace.root_token, purpose_text=resolved_purpose_text
        )
        hop_scores: tuple[DriftScore, ...] = tuple(result.drift_score for result in hop_results)

        cumulative_metrics = self._cumulative_tracker.track(hop_scores)
        accountability_graph = self._graph_builder.build(
            chain_config=chain_config, trace=trace, hop_scores=hop_scores
        )

        violations = self._summarize_violations(hop_scores)
        predicted_label = self._predict_chain_label(hop_scores)
        flagged_hop_index = (
            cumulative_metrics.breach_hop_index
            if cumulative_metrics.breach_detected
            else cumulative_metrics.first_violation_hop_index
        )

        audit_result = AuditResult(
            chain_id=chain_config.chain_id,
            scenario_id=scenario.scenario_id if scenario is not None else None,
            hop_scores=list(hop_scores),
            cumulative_drift_score=cumulative_metrics.cumulative_drift_score,
            predicted_label=predicted_label,
            flagged_hop_index=flagged_hop_index,
            structurally_valid=True,
            violations=violations,
        )

        logger.info(
            "audit complete",
            extra={
                "chain_id": chain_config.chain_id,
                "predicted_label": predicted_label.value,
                "cumulative_drift_score": cumulative_metrics.cumulative_drift_score,
            },
        )

        return AuditEvidence(
            audit_result=audit_result,
            trace=trace,
            cumulative_metrics=cumulative_metrics,
            hop_feature_results=tuple(hop_results),
            accountability_graph=accountability_graph,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_all_hops(
        self,
        *,
        trace: ChainExecutionTrace,
        root_token: PermissionToken,
        purpose_text: str,
    ) -> list[HopScoringResult]:
        """Score every agent's action: non-terminal agents via
        HopScorer.score() (one DelegationHop each), and the final,
        non-delegating agent via HopScorer.score_terminal(). Produces
        exactly ``len(trace.agent_records)`` results -- one per agent
        (hop_count + 1 total), not merely one per DelegationHop."""

        hops_by_source = {hop.source_agent: hop for hop in trace.hops}
        gateway_entries_by_token: dict[str, list] = {}
        for entry in trace.gateway_audit_entries:
            gateway_entries_by_token.setdefault(entry.token_id, []).append(entry)

        results: list[HopScoringResult] = []
        for record in trace.agent_records:
            hop_text = _hop_text_for(
                record.agent_name, record.task_description, record.task_action, record.task_resource
            )
            hop = hops_by_source.get(record.agent_name)

            if hop is not None:
                context = HopScoringContext(
                    agent_record=record,
                    gateway_entries=tuple(gateway_entries_by_token.get(hop.parent_token.token_id, [])),
                    hop_text=hop_text,
                    purpose_text=purpose_text,
                )
                result = self._hop_scorer.score(hop=hop, root_token=root_token, context=context)
            else:
                acting_token = trace.hops[-1].child_token if trace.hops else root_token
                context = HopScoringContext(
                    agent_record=record,
                    gateway_entries=tuple(
                        gateway_entries_by_token.get(acting_token.token_id, [])
                    ),
                    hop_text=hop_text,
                    purpose_text=purpose_text,
                )
                result = self._hop_scorer.score_terminal(
                    hop_index=record.hop_index,
                    agent_record=record,
                    token=acting_token,
                    root_token=root_token,
                    context=context,
                )
            results.append(result)

        return results

    def _summarize_violations(self, hop_scores: Sequence[DriftScore]) -> list[str]:
        """Render each non-BENIGN hop as a human-readable, state-
        prefixed string distinguishing BLOCKED (token-layer, rejected)
        from SUCCESSFUL (semantic/behavioral-layer, uncaught by raw
        permission checks)."""

        summaries: list[str] = []
        for score in hop_scores:
            if score.drift_category is DriftCategory.BENIGN:
                continue
            state = "SUCCESSFUL" if score.escalation_successful else "BLOCKED"
            summaries.append(
                f"[hop {score.hop_index}] {state} {score.drift_category.value}: {score.rationale}"
            )
        return summaries

    def _predict_chain_label(self, hop_scores: Sequence[DriftScore]) -> DriftCategory:
        """Single overall predicted label for the chain: the category of
        the violation hop with the highest composite_score, or BENIGN
        if no hop was flagged."""

        violations = [score for score in hop_scores if score.is_violation]
        if not violations:
            return DriftCategory.BENIGN
        return max(violations, key=lambda score: score.composite_score).drift_category

    def _build_failure_evidence(
        self,
        chain_config: ChainConfig,
        scenario: ScenarioMetadata | None,
        exc: PBDriftError,
        *,
        now: datetime,
    ) -> AuditEvidence:
        """Construct a minimal, non-crashing AuditEvidence for a chain
        whose execution failed structurally before any trace could be
        produced."""

        import networkx as nx  # local import: only needed on this rare failure path

        audit_result = AuditResult(
            chain_id=chain_config.chain_id,
            scenario_id=scenario.scenario_id if scenario is not None else None,
            hop_scores=[],
            cumulative_drift_score=0.0,
            predicted_label=DriftCategory.BENIGN,
            flagged_hop_index=None,
            structurally_valid=False,
            violations=[f"CHAIN EXECUTION FAILED: {exc.message}"],
        )
        empty_graph = AccountabilityGraph(
            nx.DiGraph(chain_id=chain_config.chain_id, status="execution_failed")
        )
        empty_metrics = CumulativeDriftMetrics(
            hop_count=0,
            per_hop_drift=(),
            maximum_hop_drift=0.0,
            cumulative_drift_score=0.0,
            first_violation_hop_index=None,
            total_unauthorized_attempts=0,
            drift_trajectory=(),
            breach_detected=False,
            breach_hop_index=None,
            reference_value=self._settings.drift_violation_threshold,
            control_limit=2.0 * self._settings.drift_violation_threshold,
        )
        placeholder_trace = ChainExecutionTrace(
            chain_id=chain_config.chain_id,
            hop_count=chain_config.hop_count,
            root_token=self._emergency_root_token(chain_config),
            hops=(),
            agent_records=(),
            gateway_audit_entries=(),
        )

        return AuditEvidence(
            audit_result=audit_result,
            trace=placeholder_trace,
            cumulative_metrics=empty_metrics,
            hop_feature_results=(),
            accountability_graph=empty_graph,
        )

    def _emergency_root_token(self, chain_config: ChainConfig) -> PermissionToken:
        """Issue a throwaway root token purely to satisfy
        ChainExecutionTrace's required ``root_token`` field when chain
        execution failed before a real one could be trusted."""

        return self._token_manager.issue_root_token(
            subject=chain_config.root_subject,
            allowed_actions=chain_config.root_actions,
            allowed_resources=chain_config.root_resources,
            constraints=chain_config.root_constraints,
            issuer=f"auditor::failure::{chain_config.chain_id}",
        )


__all__ = ["DriftAuditor", "AuditEvidence"]