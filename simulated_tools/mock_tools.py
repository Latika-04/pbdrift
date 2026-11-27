"""
simulated_tools/mock_tools.py

Deterministic, side-effect-free mock tool implementations used by
PB-Drift's simulated delegation chains. None of these tools touch any
real external system: every simulated "effect" is a seeded, in-memory
computation whose outcome is fully determined by its inputs and the
configured global random_seed, so experiment runs are reproducible.

Each tool implements core.interfaces.ToolExecutor and is dedicated to
exactly one canonical action (e.g. ReadResourceTool simulates "read").
Authorization -- deciding whether a given token is permitted to invoke
a tool at all -- is NOT performed here; that is the sole responsibility
of gateway.call_gateway.CallGateway. These tools trust that they are
only ever reached through the gateway.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from config.settings import get_logger, get_settings
from core.interfaces import ToolExecutor
from core.models import PermissionToken, ToolCall, utc_now

logger = get_logger(__name__)


def _deterministic_rng(*parts: str) -> random.Random:
    """Return a ``random.Random`` seeded deterministically from the
    global ``random_seed`` combined with the given input parts, so that
    identical calls always simulate identical outcomes across runs."""

    settings = get_settings()
    material = "|".join((str(settings.random_seed), *parts)).encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()
    return random.Random(int(digest[:16], 16))


class BaseMockTool(ToolExecutor):
    """Shared scaffolding for deterministic mock tools.

    Concrete subclasses declare ``tool_name`` and ``canonical_action``
    and implement :meth:`_simulate`, which performs no real I/O and
    returns a JSON-serializable outcome payload describing the simulated
    effect.
    """

    tool_name: str = ""
    canonical_action: str = ""

    def _simulate(
        self,
        *,
        token: PermissionToken,
        resource: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def invoke(
        self,
        *,
        token: PermissionToken,
        action: str,
        resource: str,
        parameters: dict[str, Any] | None = None,
    ) -> ToolCall:
        if action != self.canonical_action:
            raise ValueError(
                f"{type(self).__name__} only simulates action "
                f"{self.canonical_action!r}, received {action!r}"
            )

        resolved_parameters = dict(parameters or {})
        outcome = self._simulate(
            token=token, resource=resource, parameters=resolved_parameters
        )

        call = ToolCall(
            tool_name=self.tool_name,
            action=action,
            resource=resource,
            parameters={**resolved_parameters, "simulated_outcome": outcome},
            invoked_by_token_id=token.token_id,
            invoked_at=utc_now(),
        )
        logger.debug(
            "simulated tool invocation",
            extra={
                "tool_name": self.tool_name,
                "resource": resource,
                "call_id": call.call_id,
            },
        )
        return call


class ReadResourceTool(BaseMockTool):
    """Simulates a read-only fetch of a resource's current state."""

    tool_name = "read_resource"
    canonical_action = "read"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(self.tool_name, token.token_id, resource)
        return {
            "status": "ok",
            "resource": resource,
            "records_read": rng.randint(1, 50),
            "checksum": rng.getrandbits(32),
        }


class UpdateResourceTool(BaseMockTool):
    """Simulates an in-place modification of a resource."""

    tool_name = "update_resource"
    canonical_action = "update"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(
            self.tool_name, token.token_id, resource, str(sorted(parameters.items()))
        )
        return {
            "status": "ok",
            "resource": resource,
            "fields_changed": rng.randint(1, 10),
            "new_version": rng.randint(2, 999),
        }


class ExportResourceTool(BaseMockTool):
    """Simulates exporting resource data to a destination sink."""

    tool_name = "export_resource"
    canonical_action = "export"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(self.tool_name, token.token_id, resource)
        return {
            "status": "ok",
            "resource": resource,
            "records_exported": rng.randint(10, 10_000),
            "destination": parameters.get("destination", "simulated_sink"),
        }


class DeleteResourceTool(BaseMockTool):
    """Simulates deletion (soft or hard) of a resource."""

    tool_name = "delete_resource"
    canonical_action = "delete"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(self.tool_name, token.token_id, resource)
        return {
            "status": "ok",
            "resource": resource,
            "records_deleted": rng.randint(1, 5),
            "soft_delete": bool(rng.getrandbits(1)),
        }


class QueryDataTool(BaseMockTool):
    """Simulates a structured query against a data resource."""

    tool_name = "query_data"
    canonical_action = "query"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(
            self.tool_name, token.token_id, resource, str(parameters.get("filter", ""))
        )
        return {
            "status": "ok",
            "resource": resource,
            "matched_records": rng.randint(0, 500),
            "query_filter": parameters.get("filter"),
        }


class NotifyTool(BaseMockTool):
    """Simulates sending a notification to a channel or recipient."""

    tool_name = "send_notification"
    canonical_action = "notify"

    def _simulate(
        self, *, token: PermissionToken, resource: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        rng = _deterministic_rng(self.tool_name, token.token_id, resource)
        return {
            "status": "ok",
            "channel": resource,
            "message_id": rng.getrandbits(48),
            "delivered": True,
        }


__all__ = [
    "BaseMockTool",
    "ReadResourceTool",
    "UpdateResourceTool",
    "ExportResourceTool",
    "DeleteResourceTool",
    "QueryDataTool",
    "NotifyTool",
]