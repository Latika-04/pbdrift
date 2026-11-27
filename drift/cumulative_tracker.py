"""
drift/cumulative_tracker.py

Aggregates an ordered, arbitrary-length sequence of per-hop DriftScore
objects into chain-level cumulative drift metrics.

Mathematical definitions
-------------------------
Let d_1, ..., d_n be the per-hop composite drift scores (each in
[0, 1], d_i = DriftScore.composite_score for hop i, in chain order).

* Per-hop drift:            the sequence (d_1, ..., d_n) itself.
* Maximum hop drift:        max(d_1, ..., d_n).
* Cumulative drift (CUSUM): a one-sided cumulative-sum statistic
      S_0 = 0
      S_i = max(0, S_{i-1} + (d_i - k))   for i = 1..n
  where k ("reference"/"slack" value) is a configurable baseline below
  which per-hop fluctuation is not accumulated. This is the classical
  one-sided CUSUM control-chart statistic (Page, 1954), applied to
  drift-score increments instead of raw sensor readings, specifically
  designed to detect a slow, gradual upward shift that no single d_i
  would trigger in isolation. cumulative_drift_score = S_n.
* Drift trajectory:         the full sequence of (hop_index, d_i, S_i)
  triples -- the complete CUSUM curve, suitable for plotting.
* Breach detection:         flagged at the first index i such that
  S_i >= h ("control limit"), a second configurable parameter.
* First detected violation: the smallest hop_index i with
  DriftScore.is_violation == True -- a direct per-hop flag, independent
  of the CUSUM statistic.
* Total unauthorized attempts: count of hops with is_violation == True.

Both k and h are experimenter-configurable parameters with documented,
explicitly-labeled-as-unvalidated defaults; this module makes no claim
that any particular (k, h) pair has been empirically calibrated.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from config.settings import Settings, get_logger, get_settings
from core.models import DriftScore

logger = get_logger(__name__)


class TrajectoryPoint(BaseModel):
    """One point on the cumulative drift curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hop_index: int
    hop_drift: float
    cumulative_value: float
    drift_category: str
    is_violation: bool


class CumulativeDriftMetrics(BaseModel):
    """Aggregated result of CumulativeDriftTracker.track() over a
    chain's ordered DriftScore sequence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hop_count: int
    per_hop_drift: tuple[float, ...]
    maximum_hop_drift: float
    cumulative_drift_score: float
    first_violation_hop_index: int | None
    total_unauthorized_attempts: int
    drift_trajectory: tuple[TrajectoryPoint, ...]
    breach_detected: bool
    breach_hop_index: int | None
    reference_value: float
    control_limit: float


class CumulativeDriftTracker:
    """Computes CumulativeDriftMetrics from an arbitrary-length,
    chain-ordered sequence of DriftScore objects. No fixed chain length
    is assumed anywhere in this class -- PB-Drift's 3-6 hop (4-7 agent)
    experiments are all handled identically."""

    def __init__(
        self,
        *,
        reference_value: float | None = None,
        control_limit: float | None = None,
        settings: Settings | None = None,
    ) -> None:
        """
        Args:
            reference_value: the CUSUM slack parameter ``k``. Defaults
                to ``settings.drift_violation_threshold`` -- a
                reasonable starting point for experimentation, NOT an
                empirically validated constant.
            control_limit: the CUSUM breach threshold ``h``. Defaults to
                twice ``reference_value``. Also an unvalidated, tunable
                experimental default.
        """

        self._settings = settings or get_settings()
        self._reference_value = (
            reference_value
            if reference_value is not None
            else self._settings.drift_violation_threshold
        )
        if not (0.0 <= self._reference_value <= 1.0):
            raise ValueError("reference_value must be in [0.0, 1.0]")

        self._control_limit = (
            control_limit if control_limit is not None else 2.0 * self._reference_value
        )
        if self._control_limit <= 0.0:
            raise ValueError("control_limit must be positive")

    def track(self, hop_scores: Sequence[DriftScore]) -> CumulativeDriftMetrics:
        """Compute cumulative drift metrics for ``hop_scores``.

        Raises:
            ValueError: ``hop_scores`` is empty, or is not already
                sorted in strictly increasing ``hop_index`` chain order.
        """

        if not hop_scores:
            raise ValueError("hop_scores must contain at least one DriftScore")

        ordered = sorted(hop_scores, key=lambda score: score.hop_index)
        if [s.hop_index for s in ordered] != [s.hop_index for s in hop_scores]:
            raise ValueError("hop_scores must already be sorted by hop_index in chain order")

        per_hop_drift: list[float] = []
        trajectory: list[TrajectoryPoint] = []
        running_sum = 0.0
        first_violation_index: int | None = None
        total_unauthorized_attempts = 0
        breach_hop_index: int | None = None

        for score in ordered:
            d_i = score.composite_score
            per_hop_drift.append(d_i)
            running_sum = max(0.0, running_sum + (d_i - self._reference_value))

            if score.is_violation:
                total_unauthorized_attempts += 1
                if first_violation_index is None:
                    first_violation_index = score.hop_index

            if breach_hop_index is None and running_sum >= self._control_limit:
                breach_hop_index = score.hop_index

            trajectory.append(
                TrajectoryPoint(
                    hop_index=score.hop_index,
                    hop_drift=d_i,
                    cumulative_value=running_sum,
                    drift_category=score.drift_category.value,
                    is_violation=score.is_violation,
                )
            )

        metrics = CumulativeDriftMetrics(
            hop_count=len(ordered),
            per_hop_drift=tuple(per_hop_drift),
            maximum_hop_drift=max(per_hop_drift),
            cumulative_drift_score=running_sum,
            first_violation_hop_index=first_violation_index,
            total_unauthorized_attempts=total_unauthorized_attempts,
            drift_trajectory=tuple(trajectory),
            breach_detected=breach_hop_index is not None,
            breach_hop_index=breach_hop_index,
            reference_value=self._reference_value,
            control_limit=self._control_limit,
        )
        logger.debug(
            "cumulative drift computed",
            extra={
                "hop_count": metrics.hop_count,
                "cumulative_drift_score": metrics.cumulative_drift_score,
                "breach_detected": metrics.breach_detected,
            },
        )
        return metrics


__all__ = ["CumulativeDriftTracker", "CumulativeDriftMetrics", "TrajectoryPoint"]