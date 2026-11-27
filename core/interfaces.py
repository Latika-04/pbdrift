"""
core/interfaces.py

Abstract contracts that decouple PB-Drift's business logic from any
specific implementation, per the Dependency Inversion Principle.
Concrete implementations (``delegation/token_manager.py``,
``delegation/token_validator.py``, and future scorer/agent/tool
modules) depend on these interfaces; nothing in this module depends on
them back.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from core.models import DelegationHop, DriftScore, PermissionToken, ToolCall


class TokenIssuer(ABC):
    """Issues root permission tokens and attenuates them into narrower
    child tokens across a delegation chain."""

    @abstractmethod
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
        """Issue a new root (parentless) ``PermissionToken``."""
        raise NotImplementedError

    @abstractmethod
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
        """Derive a child token from ``parent_token`` that is guaranteed
        to hold no more authority than its parent."""
        raise NotImplementedError


class TokenValidator(ABC):
    """Validates individual tokens and parent-child / full-chain
    relationships between them."""

    @abstractmethod
    def validate_token(self, token: PermissionToken, *, now: datetime | None = None) -> None:
        """Raise a ``core.exceptions.TokenError`` subclass if ``token`` is
        structurally invalid or outside its validity window."""
        raise NotImplementedError

    @abstractmethod
    def validate_attenuation(self, parent: PermissionToken, child: PermissionToken) -> None:
        """Raise a ``core.exceptions.TokenError`` subclass if ``child`` is
        not a valid, non-escalating attenuation of ``parent``."""
        raise NotImplementedError

    @abstractmethod
    def validate_chain(self, tokens: Sequence[PermissionToken]) -> None:
        """Raise a ``core.exceptions.TokenError`` subclass if ``tokens``
        (ordered root-first) does not form a valid, acyclic,
        non-escalating delegation chain of a supported length."""
        raise NotImplementedError


class DriftScorer(ABC):
    """Scores a single delegation hop for semantic/purpose drift relative
    to the chain's originating purpose."""

    @abstractmethod
    def score_hop(self, hop: DelegationHop, *, root_token: PermissionToken) -> DriftScore:
        raise NotImplementedError


class DelegationAgent(ABC):
    """An agent participating in a simulated delegation chain."""

    @abstractmethod
    def delegate(self, incoming_token: PermissionToken) -> PermissionToken:
        """Receive ``incoming_token`` and return the attenuated token this
        agent issues to the next hop (or to a tool invocation)."""
        raise NotImplementedError


class ToolExecutor(ABC):
    """Executes a tool invocation under a given, already-validated
    permission token."""

    @abstractmethod
    def invoke(
        self,
        *,
        token: PermissionToken,
        action: str,
        resource: str,
        parameters: dict[str, Any] | None = None,
    ) -> ToolCall:
        raise NotImplementedError


__all__ = [
    "TokenIssuer",
    "TokenValidator",
    "DriftScorer",
    "DelegationAgent",
    "ToolExecutor",
]