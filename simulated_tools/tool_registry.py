"""
simulated_tools/tool_registry.py

Registry providing name-based lookup of ToolExecutor implementations.

ToolRegistry performs no authorization decisions of its own -- it is a
pure dispatch mechanism. gateway.call_gateway.CallGateway is the only
component that should call ToolRegistry.get(); enforcing authorization
before dispatch is the gateway's responsibility, not the registry's.
"""

from __future__ import annotations

from core.exceptions import PBDriftError
from core.interfaces import ToolExecutor
from simulated_tools.mock_tools import (
    DeleteResourceTool,
    ExportResourceTool,
    NotifyTool,
    QueryDataTool,
    ReadResourceTool,
    UpdateResourceTool,
)


class ToolNotRegisteredError(PBDriftError):
    """Raised when a requested tool name has no registered ToolExecutor."""


class ToolRegistry:
    """Name -> ToolExecutor lookup table.

    Ships with the six canonical mock tools registered by default
    (``read_resource``, ``update_resource``, ``export_resource``,
    ``delete_resource``, ``query_data``, ``send_notification``), but
    additional or replacement executors can be supplied via the
    constructor or :meth:`register`, e.g. for unit tests.
    """

    def __init__(self, *, executors: dict[str, ToolExecutor] | None = None) -> None:
        self._executors: dict[str, ToolExecutor] = dict(
            executors if executors is not None else self._default_executors()
        )

    @staticmethod
    def _default_executors() -> dict[str, ToolExecutor]:
        return {
            "read_resource": ReadResourceTool(),
            "update_resource": UpdateResourceTool(),
            "export_resource": ExportResourceTool(),
            "delete_resource": DeleteResourceTool(),
            "query_data": QueryDataTool(),
            "send_notification": NotifyTool(),
        }

    def get(self, tool_name: str) -> ToolExecutor:
        """Return the ToolExecutor registered under ``tool_name``.

        Raises:
            ToolNotRegisteredError: if no executor is registered under
                that name.
        """

        try:
            return self._executors[tool_name]
        except KeyError as exc:
            raise ToolNotRegisteredError(
                f"no tool registered under name {tool_name!r}",
                details={
                    "tool_name": tool_name,
                    "known_tools": sorted(self._executors),
                },
            ) from exc

    def list_tool_names(self) -> tuple[str, ...]:
        """Return the names of every currently registered tool, sorted
        for deterministic iteration order."""

        return tuple(sorted(self._executors))

    def register(self, *, tool_name: str, executor: ToolExecutor) -> None:
        """Register or replace the executor bound to ``tool_name``."""

        self._executors[tool_name] = executor


__all__ = ["ToolRegistry", "ToolNotRegisteredError"]