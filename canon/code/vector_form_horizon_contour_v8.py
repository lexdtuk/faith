"""
vector_form_horizon_contour_v8.py

V8 extension: Contextual Observer.
Adds explicit comparison of prior/current context and an inference gate.
The module does not infer facts from prose: observations and their epistemic
statuses must be supplied by the caller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vector_form_horizon_contour import (
    ContourStepResult,
    EpistemicClaim,
    EpistemicStatus,
    FormDefinition,
    HorizonPlane,
    HorizonShiftContext,
    PolarityAssessment,
    PolarityMode,
    ProtocolValidationError,
    RoleAndSystemInvariants,
    VectorFormHorizonContour,
)


class InferenceDisposition(str, Enum):
    ALLOW = "allow"
    HOLD_FOR_CLARIFICATION = "hold_for_clarification"
    HOLD_FOR_EVIDENCE = "hold_for_evidence"


@dataclass(frozen=True)
class ContextSnapshot:
    """Явно заданный снимок контекста в конкретный момент."""

    label: str
    observed_conditions: Tuple[str, ...]
    observer_frame: str
    evidence_notes: str = ""

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("label должен быть непустой строкой")
        if not self.observer_frame.strip():
            raise ValueError("observer_frame должен быть непустой строкой")
        if any(not item.strip() for item in self.observed_conditions):
            raise ValueError("observed_conditions не должен содержать пустые элементы")


@dataclass
class ContextualObserverAssessment:
    """Сопоставляет изменения условий и позиции наблюдателя."""

    prior: ContextSnapshot
    current: ContextSnapshot
    world_conditions_added: List[str]
    world_conditions_removed: List[str]
    observer_frame_changed: bool
    evidence_for_world_change_present: bool
    interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prior_label": self.prior.label,
            "current_label": self.current.label,
            "world_conditions_added": list(self.world_conditions_added),
            "world_conditions_removed": list(self.world_conditions_removed),
            "observer_frame_changed": self.observer_frame_changed,
            "evidence_for_world_change_present": self.evidence_for_world_change_present,
            "interpretation": self.interpretation,
        }


@dataclass
class V8ContourResult:
    base_result: ContourStepResult
    context_assessment: Optional[ContextualObserverAssessment]
    inference_gate: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_result": self.base_result.to_dict(),
            "context_assessment": (
                self.context_assessment.to_dict()
                if self.context_assessment is not None
                else None
            ),
            "inference_gate": dict(self.inference_gate),
        }


class ContextualObserver(VectorFormHorizonContour):
    """
    V8: сохраняет V7-контур и добавляет:
    1) сравнение двух явно заданных снимков контекста;
    2) различение изменения условий и позиции наблюдателя;
    3) шлюз, удерживающий вывод при неразрешённой неоднозначности.
    """

    def assess_context_shift(
        self,
        prior: ContextSnapshot,
        current: ContextSnapshot,
        *,
        evidence_for_world_change_present: bool,
    ) -> ContextualObserverAssessment:
        if not isinstance(prior, ContextSnapshot) or not isinstance(current, ContextSnapshot):
            raise TypeError("prior и current должны быть ContextSnapshot")

        prior_set = set(prior.observed_conditions)
        current_set = set(current.observed_conditions)
        added = sorted(current_set - prior_set)
        removed = sorted(prior_set - current_set)
        frame_changed = prior.observer_frame != current.observer_frame

        if (added or removed) and evidence_for_world_change_present and frame_changed:
            interpretation = "BOTH_WORLD_AND_OBSERVER_CHANGED"
        elif (added or removed) and evidence_for_world_change_present:
            interpretation = "WORLD_CHANGE_SUPPORTED"
        elif frame_changed and not (added or removed):
            interpretation = "OBSERVER_FRAME_CHANGED_ONLY"
        elif (added or removed) and not evidence_for_world_change_present:
            interpretation = "REPORTED_DIFFERENCE_NOT_YET_VERIFIED"
        elif frame_changed:
            interpretation = "OBSERVER_FRAME_CHANGED_WITHOUT_RECORDED_WORLD_DELTA"
        else:
            interpretation = "NO_RECORDED_CHANGE"

        return ContextualObserverAssessment(
            prior=prior,
            current=current,
            world_conditions_added=added,
            world_conditions_removed=removed,
            observer_frame_changed=frame_changed,
            evidence_for_world_change_present=evidence_for_world_change_present,
            interpretation=interpretation,
        )

    def inference_gate(
        self,
        *,
        horizon: Optional[HorizonShiftContext],
        context_assessment: Optional[ContextualObserverAssessment],
        claims: Sequence[EpistemicClaim],
        guard_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(claims, (list, tuple)):
            raise TypeError("claims должен быть последовательностью EpistemicClaim")
        if any(not isinstance(claim, EpistemicClaim) for claim in claims):
            raise TypeError("каждый элемент claims должен быть EpistemicClaim")

        reasons: List[str] = []

        if horizon is not None and horizon.plane == HorizonPlane.MIXED_UNPARTITIONED:
            reasons.append("horizon_planes_not_disambiguated")

        if context_assessment is not None:
            if context_assessment.interpretation == "REPORTED_DIFFERENCE_NOT_YET_VERIFIED":
                reasons.append("world_change_reported_without_supporting_evidence")

        if guard_state.get("reset_triggered"):
            reasons.append("grounding_reset_triggered")

        unsupported_intent_claims = [
            claim.text for claim in claims
            if claim.status == EpistemicStatus.HYPOTHESIS
        ]

        if reasons:
            disposition = InferenceDisposition.HOLD_FOR_CLARIFICATION
        elif unsupported_intent_claims:
            disposition = InferenceDisposition.HOLD_FOR_EVIDENCE
        else:
            disposition = InferenceDisposition.ALLOW

        return {
            "disposition": disposition.value,
            "inference_permitted": disposition == InferenceDisposition.ALLOW,
            "reasons": reasons,
            "hypotheses_requiring_evidence": unsupported_intent_claims,
            "rule": (
                "A reset may stop unsupported conclusions without stopping "
                "observation, evidence collection, or question generation."
            ),
        }

    def run_v8(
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
    ) -> V8ContourResult:
        if not math.isfinite(coercion_or_isolation_score):
            raise ValueError("coercion_or_isolation_score должен быть конечным числом")
        if not math.isfinite(drift_score):
            raise ValueError("drift_score должен быть конечным числом")
        if (prior_context is None) != (current_context is None):
            raise ValueError("prior_context и current_context должны передаваться вместе")

        context_assessment = None
        if prior_context is not None and current_context is not None:
            context_assessment = self.assess_context_shift(
                prior_context,
                current_context,
                evidence_for_world_change_present=evidence_for_world_change_present,
            )

        base = self.run_step(
            form_name=form_name,
            form_description=form_description,
            coercion_or_isolation_score=coercion_or_isolation_score,
            drift_score=drift_score,
            claims=claims,
            horizon=horizon,
            criteria_checked=criteria_checked,
        )

        gate = self.inference_gate(
            horizon=horizon,
            context_assessment=context_assessment,
            claims=claims,
            guard_state=base.step_3_guard_and_reset,
        )

        # Attach the V8 gate to the discovery result without mutating the
        # original V7 API or silently rewriting the epistemic statuses.
        base.step_4_discovery_vector["inference_gate"] = dict(gate)
        if context_assessment is not None:
            base.step_4_discovery_vector["context_assessment"] = context_assessment.to_dict()

        return V8ContourResult(
            base_result=base,
            context_assessment=context_assessment,
            inference_gate=gate,
        )


def _v8_self_test() -> None:
    observer = ContextualObserver()

    prior = ContextSnapshot(
        label="before",
        observed_conditions=("stable_schedule", "same_interface"),
        observer_frame="initial_view",
    )
    current = ContextSnapshot(
        label="after",
        observed_conditions=("stable_schedule", "new_signal", "same_interface"),
        observer_frame="more_suspicious_view",
    )

    assessment = observer.assess_context_shift(
        prior,
        current,
        evidence_for_world_change_present=False,
    )
    assert assessment.world_conditions_added == ["new_signal"]
    assert assessment.observer_frame_changed is True
    assert assessment.interpretation == "REPORTED_DIFFERENCE_NOT_YET_VERIFIED"

    result = observer.run_v8(
        form_name="context_shift_test",
        form_description="Separate changed conditions from changed observer frame.",
        coercion_or_isolation_score=0.1,
        drift_score=0.1,
        claims=[
            EpistemicClaim("A new signal was reported.", EpistemicStatus.UNKNOWN),
            EpistemicClaim("The system changed its intention.", EpistemicStatus.HYPOTHESIS),
        ],
        horizon=HorizonShiftContext(
            raw_horizon_statement="The horizon has moved.",
            plane=HorizonPlane.MIXED_UNPARTITIONED,
            context_changed=True,
            new_thresholds_detected=True,
        ),
        prior_context=prior,
        current_context=current,
        evidence_for_world_change_present=False,
    )
    assert result.inference_gate["disposition"] == "hold_for_clarification"
    assert result.inference_gate["inference_permitted"] is False
    assert result.base_result.step_4_discovery_vector["vector_mode"] == "OPEN_BOUNDED_DISCOVERY"

    # A reset blocks unsupported inference, not the continuation of observation.
    assert result.base_result.step_4_discovery_vector["epistemic_partition"]["unknown_count"] == 1

    print("Все V8 self-тесты пройдены.")


if __name__ == "__main__":
    _v8_self_test()
