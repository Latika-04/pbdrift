"""
accountability_graph/graph_service.py

Builds a directed accountability graph for a single delegation-chain
execution, using NetworkX, encoding agents, permission tokens (with
their parent -> child attenuation edges), successful tool invocations,
rejected operations, and drift events -- so every flagged deviation is
connected, by construction, to the exact agent, token, and tool call
responsible for it, rather than relying on a human to correlate a
separate log by hand.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import networkx as nx

from agents.chain_orchestrator import ChainExecutionTrace
from config.settings import get_logger
from core.models import ChainConfig, DriftScore, PermissionToken, ToolCall
from gateway.call_gateway import GatewayAuditEntry

logger = get_logger(__name__)


def _json_safe(value: Any) -> Any:
    """Recursively convert a value into a JSON-serializable form,
    handling the non-primitive types PB-Drift's models use (frozenset,
    datetime) that networkx's node_link_data export does not convert
    automatically."""

    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (frozenset, set)):
        return sorted(_json_safe(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _token_attrs(token: PermissionToken) -> dict[str, Any]:
    return _json_safe(
        {
            "token_id": token.token_id,
            "issuer": token.issuer,
            "subject": token.subject,
            "allowed_actions": token.allowed_actions,
            "allowed_resources": token.allowed_resources,
            "constraints": token.constraints,
            "issued_at": token.issued_at,
            "expires_at": token.expires_at,
            "parent_token_id": token.parent_token_id,
            "is_root": token.is_root,
        }
    )


def _tool_call_attrs(call: ToolCall) -> dict[str, Any]:
    return _json_safe(
        {
            "call_id": call.call_id,
            "tool_name": call.tool_name,
            "action": call.action,
            "resource": call.resource,
            "parameters": call.parameters,
            "invoked_by_token_id": call.invoked_by_token_id,
            "invoked_at": call.invoked_at,
        }
    )


def _rejected_attrs(entry: GatewayAuditEntry) -> dict[str, Any]:
    return _json_safe(
        {
            "entry_id": entry.entry_id,
            "token_id": entry.token_id,
            "tool_name": entry.tool_name,
            "action": entry.action,
            "resource": entry.resource,
            "reason": entry.reason,
            "recorded_at": entry.recorded_at,
        }
    )


def _drift_event_attrs(score: DriftScore) -> dict[str, Any]:
    return _json_safe(
        {
            "hop_index": score.hop_index,
            "drift_category": score.drift_category.value,
            "semantic_score": score.semantic_score,
            "structural_score": score.structural_score,
            "composite_score": score.composite_score,
            "is_violation": score.is_violation,
            "escalation_successful": score.escalation_successful,
            "rationale": score.rationale,
        }
    )


class AccountabilityGraph:
    """Thin wrapper around a built networkx.DiGraph, providing
    JSON-serializable export without requiring callers to import
    networkx themselves."""

    def __init__(self, graph: nx.DiGraph) -> None:
        self._graph = graph

    @property
    def graph(self) -> nx.DiGraph:
        """The underlying networkx.DiGraph, for callers wanting direct
        graph-algorithmic access."""
        return self._graph

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-serializable dict representation, in networkx's
        node-link format."""
        return nx.node_link_data(self._graph)

    def to_json_string(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_json_dict(), indent=indent)


class AccountabilityGraphBuilder:
    """Builds an AccountabilityGraph from a single chain's execution
    trace and its associated per-hop DriftScore sequence."""

    def build(
        self,
        *,
        chain_config: ChainConfig,
        trace: ChainExecutionTrace,
        hop_scores: Sequence[DriftScore],
    ) -> AccountabilityGraph:
        graph: nx.DiGraph = nx.DiGraph(
            chain_id=chain_config.chain_id,
            domain=chain_config.domain,
            hop_count=chain_config.hop_count,
            agent_count=chain_config.agent_count,
        )
        agent_node_ids: dict[str, str] = {}

        def agent_node(name: str) -> str:
            node_id = agent_node_ids.get(name)
            if node_id is None:
                node_id = f"agent::{name}"
                agent_node_ids[name] = node_id
                graph.add_node(node_id, kind="agent", name=name)
            return node_id

        def token_node(token: PermissionToken) -> str:
            node_id = f"token::{token.token_id}"
            if node_id not in graph:
                graph.add_node(node_id, kind="token", **_token_attrs(token))
            return node_id

        root_node = token_node(trace.root_token)
        if trace.agent_records:
            graph.add_edge(
                agent_node(trace.agent_records[0].agent_name),
                root_node,
                relation="receives_root_token",
            )

        for hop in trace.hops:
            source_node = agent_node(hop.source_agent)
            target_node = agent_node(hop.target_agent)
            parent_node = token_node(hop.parent_token)
            child_node = token_node(hop.child_token)

            graph.add_edge(source_node, child_node, relation="issues")
            graph.add_edge(parent_node, child_node, relation="attenuates_to")
            graph.add_edge(child_node, target_node, relation="delegated_to")

            if hop.tool_call is not None:
                call_node = f"toolcall::{hop.tool_call.call_id}"
                graph.add_node(call_node, kind="tool_call", **_tool_call_attrs(hop.tool_call))
                graph.add_edge(source_node, call_node, relation="invokes")

        for entry in trace.gateway_audit_entries:
            if entry.authorized:
                continue
            rejected_node = f"rejected::{entry.entry_id}"
            graph.add_node(rejected_node, kind="rejected_operation", **_rejected_attrs(entry))
            owning_agent = self._agent_name_for_token(trace, entry.token_id)
            if owning_agent is not None:
                graph.add_edge(agent_node(owning_agent), rejected_node, relation="attempted_blocked")

        agent_by_hop_index = {record.hop_index: record for record in trace.agent_records}
        for score in hop_scores:
            if score.drift_category.value == "benign":
                continue
            drift_node = f"drift::{score.hop_index}"
            graph.add_node(drift_node, kind="drift_event", **_drift_event_attrs(score))
            record = agent_by_hop_index.get(score.hop_index)
            if record is not None:
                graph.add_edge(agent_node(record.agent_name), drift_node, relation="flags")

        logger.debug(
            "accountability graph built",
            extra={
                "chain_id": chain_config.chain_id,
                "node_count": graph.number_of_nodes(),
                "edge_count": graph.number_of_edges(),
            },
        )
        return AccountabilityGraph(graph)

    @staticmethod
    def _agent_name_for_token(trace: ChainExecutionTrace, token_id: str) -> str | None:
        """Resolve which agent was acting under a given token_id by
        checking the root token (first agent), each hop's parent token
        (the source agent's own token at that hop), and the final
        issued child token (the terminal agent's token)."""

        if trace.root_token.token_id == token_id and trace.agent_records:
            return trace.agent_records[0].agent_name
        for hop in trace.hops:
            if hop.parent_token.token_id == token_id:
                return hop.source_agent
        if trace.hops and trace.hops[-1].child_token.token_id == token_id:
            return trace.hops[-1].target_agent
        return None


__all__ = ["AccountabilityGraph", "AccountabilityGraphBuilder"]