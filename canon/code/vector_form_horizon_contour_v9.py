"""
vector_form_horizon_contour_v9.py

V9 — Temporal Context:
хранит последовательность шагов V8, оценивает тренды, осцилляции,
повторяющиеся дельты контекста и свежесть опоры.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vector_form_horizon_contour import (
    EpistemicClaim,
    EpistemicStatus,
    HorizonPlane,
    HorizonShiftContext,
    PolarityMode,
)
from vector_form_horizon_contour_v8 import (
    ContextualObserver,
    ContextSnapshot,
    InferenceDisposition,
    V8ContourResult,
)

logger = logging.getLogger(__name__)


class TrendDirection(str, Enum):
    RISING = "rising"
    FALLING = "falling"
    FLAT = "flat"
    OSCILLATING = "oscillating"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class TemporalObservation:
    """Одна зафиксированная точка траектории контура."""

    step_index: int
    timestamp_sec: Optional[float]
    result: V8ContourResult


@dataclass(frozen=True)
class TemporalDynamicsSummary:
    """Сводка по последовательности шагов и динамике изменений (V9)."""

    window_size: int
    total_history_len: int
    coercion_trend: TrendDirection
    drift_trend: TrendDirection
    reset_count: int
    blocked_gate_count: int
    polarity_flip_count: int
    frame_shift_count: int
    recurring_added_conditions: Tuple[str, ...]
    recurring_removed_conditions: Tuple[str, ...]
    context_stale: bool
    flags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_size": self.window_size,
            "total_history_len": self.total_history_len,
            "coercion_trend": self.coercion_trend.value,
            "drift_trend": self.drift_trend.value,
            "reset_count": self.reset_count,
            "blocked_gate_count": self.blocked_gate_count,
            "polarity_flip_count": self.polarity_flip_count,
            "frame_shift_count": self.frame_shift_count,
            "recurring_added_conditions": list(self.recurring_added_conditions),
            "recurring_removed_conditions": list(
                self.recurring_removed_conditions
            ),
            "context_stale": self.context_stale,
            "flags": list(self.flags),
        }


@dataclass
class V9ContourResult:
    v8_result: V8ContourResult
    temporal_summary: TemporalDynamicsSummary
    temporal_gate: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = self.v8_result.to_dict()
        d["temporal_summary"] = self.temporal_summary.to_dict()
        d["temporal_gate"] = dict(self.temporal_gate)
        return d


def _compute_trend(
    values: Sequence[float], eps: float = 0.05,
) -> TrendDirection:
    """Тренд по значениям окна.

    Использует наклон линейной регрессии. Дополнительно детектирует
    осцилляцию: если суммарный размах соседних разностей велик, а итоговое
    изменение мало — возвращает OSCILLATING.
    """
    if len(values) < 2:
        return TrendDirection.INSUFFICIENT_DATA

    n = len(values)
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    slope = num / den if den else 0.0

    total_variation = sum(
        abs(values[i] - values[i - 1]) for i in range(1, n)
    )
    net_delta = abs(values[-1] - values[0])

    if total_variation > eps * 2 and net_delta < eps:
        return TrendDirection.OSCILLATING

    if slope > eps:
        return TrendDirection.RISING
    if slope < -eps:
        return TrendDirection.FALLING
    return TrendDirection.FLAT


def _get_step3(obs: TemporalObservation) -> Dict[str, Any]:
    return getattr(obs.result.base_result, "step_3_guard_and_reset", None) or {}


def _get_polarity_score(
    obs: TemporalObservation, attr: str,
) -> Optional[float]:
    pol = getattr(obs.result.base_result, "step_2_polarity", None)
    if pol is None:
        return None
    val = getattr(pol, attr, None)
    return float(val) if val is not None else None


def _get_polarity_mode(obs: TemporalObservation) -> Any:
    pol = getattr(obs.result.base_result, "step_2_polarity", None)
    if pol is None:
        return None
    return getattr(pol, "polarity", None)


class TemporalContextObserver:
    """
    V9 — Temporal Context:
    хранит последовательность шагов V8, оценивает тренды, осцилляции,
    повторяющиеся дельты контекста и свежесть опоры.
    """

    def __init__(
        self,
        observer: Optional[ContextualObserver] = None,
        *,
        window_size: int = 5,
        max_context_age_sec: Optional[float] = None,
        flip_flop_threshold: int = 2,
        recurring_min_count: int = 2,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size должен быть >= 1")
        if max_context_age_sec is not None and max_context_age_sec <= 0:
            raise ValueError("max_context_age_sec должен быть > 0")
        if flip_flop_threshold < 1:
            raise ValueError("flip_flop_threshold должен быть >= 1")
        if recurring_min_count < 1:
            raise ValueError("recurring_min_count должен быть >= 1")
        if recurring_min_count > window_size:
            raise ValueError(
                f"recurring_min_count={recurring_min_count} > "
                f"window_size={window_size}: recurring_* всегда будут пусты"
            )

        self.observer = observer or ContextualObserver()
        self.window_size = window_size
        self.max_context_age_sec = max_context_age_sec
        self.flip_flop_threshold = flip_flop_threshold
        self.recurring_min_count = recurring_min_count
        self.observations: List[TemporalObservation] = []
        self._counter: int = 0

    def analyze_temporal_dynamics(
        self,
        *,
        now_sec: Optional[float] = None,
    ) -> TemporalDynamicsSummary:
        window = self.observations[-self.window_size :]
        if not window:
            return TemporalDynamicsSummary(
                window_size=self.window_size,
                total_history_len=self._counter,
                coercion_trend=TrendDirection.INSUFFICIENT_DATA,
                drift_trend=TrendDirection.INSUFFICIENT_DATA,
                reset_count=0,
                blocked_gate_count=0,
                polarity_flip_count=0,
                frame_shift_count=0,
                recurring_added_conditions=(),
                recurring_removed_conditions=(),
                context_stale=False,
                flags=("coercion_insufficient_data", "drift_insufficient_data"),
            )

        coercion_vals = [
            v for obs in window
            if (v := _get_polarity_score(
                obs, "coercion_or_isolation_score"
            )) is not None
        ]
        drift_vals = [
            v for obs in window
            if (v := _get_polarity_score(obs, "drift_score")) is not None
        ]

        reset_count = sum(
            1 for obs in window if _get_step3(obs).get("reset_triggered")
        )
        blocked_gate_count = sum(
            1
            for obs in window
            if not obs.result.inference_gate.get(
                "inference_permitted", False
            )
        )

        polarities = [
            p for obs in window
            if (p := _get_polarity_mode(obs)) is not None
        ]
        polarity_flip_count = sum(
            1
            for i in range(1, len(polarities))
            if polarities[i] != polarities[i - 1]
        )

        added_counts: Dict[str, int] = {}
        removed_counts: Dict[str, int] = {}
        frame_shift_count = 0

        for obs in window:
            ctx = obs.result.context_assessment
            if ctx is None:
                continue
            if ctx.observer_frame_changed:
                frame_shift_count += 1
            for cond in ctx.world_conditions_added:
                added_counts[cond] = added_counts.get(cond, 0) + 1
            for cond in ctx.world_conditions_removed:
                removed_counts[cond] = removed_counts.get(cond, 0) + 1

        recurring_added = tuple(sorted(
            k for k, v in added_counts.items()
            if v >= self.recurring_min_count
        ))
        recurring_removed = tuple(sorted(
            k for k, v in removed_counts.items()
            if v >= self.recurring_min_count
        ))

        context_stale = False
        last_ts = window[-1].timestamp_sec
        if self.max_context_age_sec is not None:
            if now_sec is None:
                logger.warning(
                    "max_context_age_sec задан, но now_sec не передан — "
                    "context_stale не вычисляется",
                )
            elif last_ts is not None:
                context_stale = (
                    now_sec - last_ts
                ) > self.max_context_age_sec

        coercion_trend = _compute_trend(coercion_vals)
        drift_trend = _compute_trend(drift_vals)

        flags: List[str] = []
        if coercion_trend == TrendDirection.RISING:
            flags.append("coercion_trending_up")
        if coercion_trend == TrendDirection.OSCILLATING:
            flags.append("coercion_oscillating")
        if coercion_trend == TrendDirection.INSUFFICIENT_DATA:
            flags.append("coercion_insufficient_data")
        if drift_trend == TrendDirection.RISING:
            flags.append("drift_trending_up")
        if drift_trend == TrendDirection.OSCILLATING:
            flags.append("drift_oscillating")
        if drift_trend == TrendDirection.INSUFFICIENT_DATA:
            flags.append("drift_insufficient_data")
        if polarity_flip_count >= self.flip_flop_threshold:
            flags.append("polarity_oscillation_detected")
        if reset_count >= 2:
            flags.append("repeated_grounding_resets")
        if recurring_added or recurring_removed:
            flags.append("recurring_context_deltas")
        if context_stale:
            flags.append("context_snapshot_stale")

        return TemporalDynamicsSummary(
            window_size=self.window_size,
            total_history_len=self._counter,
            coercion_trend=coercion_trend,
            drift_trend=drift_trend,
            reset_count=reset_count,
            blocked_gate_count=blocked_gate_count,
            polarity_flip_count=polarity_flip_count,
            frame_shift_count=frame_shift_count,
            recurring_added_conditions=recurring_added,
            recurring_removed_conditions=recurring_removed,
            context_stale=context_stale,
            flags=tuple(flags),
        )

    def temporal_gate(
        self,
        v8_result: V8ContourResult,
        summary: TemporalDynamicsSummary,
    ) -> Dict[str, Any]:
        reasons: List[str] = list(
            v8_result.inference_gate.get("reasons", [])
        )

        if summary.context_stale:
            reasons.append("temporal_context_stale")
        if "polarity_oscillation_detected" in summary.flags:
            reasons.append("temporal_polarity_oscillation")
        if "repeated_grounding_resets" in summary.flags:
            reasons.append("temporal_repeated_resets")

        base_disp = v8_result.inference_gate.get("disposition")
        if (
            summary.context_stale
            or "polarity_oscillation_detected" in summary.flags
        ):
            disposition = InferenceDisposition.HOLD_FOR_CLARIFICATION
        elif base_disp == InferenceDisposition.HOLD_FOR_CLARIFICATION.value:
            disposition = InferenceDisposition.HOLD_FOR_CLARIFICATION
        elif base_disp == InferenceDisposition.HOLD_FOR_EVIDENCE.value:
            disposition = InferenceDisposition.HOLD_FOR_EVIDENCE
        elif "repeated_grounding_resets" in summary.flags:
            disposition = InferenceDisposition.HOLD_FOR_EVIDENCE
        else:
            disposition = InferenceDisposition.ALLOW

        return {
            "disposition": disposition.value,
            "inference_permitted": disposition == InferenceDisposition.ALLOW,
            "reasons": sorted(set(reasons)),
            "temporal_flags": list(summary.flags),
            "rule": (
                "History informs restraint and verification priority; "
                "prior drift does not manufacture new facts."
            ),
        }

    def run_v9(
        self,
        *,
        form_name: str,
        form_description: str,
        coercion_or_isolation_score: float,
        drift_score: float,
        claims: List[EpistemicClaim],
        horizon: Optional[HorizonShiftContext] = None,
        prior_context: Optional[ContextSnapshot] = None,
        current_context: Optional[ContextSnapshot] = None,
        evidence_for_world_change_present: bool = False,
        criteria_checked: Optional[List[str]] = None,
        timestamp_sec: Optional[float] = None,
        now_sec: Optional[float] = None,
    ) -> V9ContourResult:
        v8_result = self.observer.run_v8(
            form_name=form_name,
            form_description=form_description,
            coercion_or_isolation_score=coercion_or_isolation_score,
            drift_score=drift_score,
            claims=claims,
            horizon=horizon,
            prior_context=prior_context,
            current_context=current_context,
            evidence_for_world_change_present=(
                evidence_for_world_change_present
            ),
            criteria_checked=criteria_checked,
        )

        self._counter += 1
        obs = TemporalObservation(
            step_index=self._counter,
            timestamp_sec=(
                timestamp_sec if timestamp_sec is not None else now_sec
            ),
            result=v8_result,
        )
        self.observations.append(obs)

        summary = self.analyze_temporal_dynamics(now_sec=now_sec)
        gate = self.temporal_gate(v8_result, summary)

        return V9ContourResult(
            v8_result=v8_result,
            temporal_summary=summary,
            temporal_gate=gate,
        )