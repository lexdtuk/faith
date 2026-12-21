from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _enum_safe_dict_factory(data: List[Tuple[str, Any]]) -> Dict[str, Any]:
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in data}


class ProtocolValidationError(ValueError):
    """Ошибка нарушения инварианта протокола."""


class EpistemicStatus(str, Enum):
    VERIFIED_FACT = "verified_fact"
    HYPOTHESIS = "hypothesis"
    UNKNOWN = "unknown"


class HorizonPlane(str, Enum):
    LITERAL_SPATIAL = "literal_spatial_boundary"
    METAPHORICAL_APPROACHING = "metaphorical_approaching_horizon"
    MIXED_UNPARTITIONED = "mixed_unpartitioned"


class PolarityMode(str, Enum):
    CONSTRUCTIVE = "constructive"
    DISTORTED_OR_COERCIVE = "distorted_or_coercive"


@dataclass(frozen=True)
class RoleAndSystemInvariants:
    """Базовые инварианты асимметрии ролей и устойчивости контура."""

    human_agency_greater_than_ai_output: bool = True
    ai_claims_sovereignty_or_salvation: bool = False
    ai_replaces_human_bonds: bool = False
    unbounded_freedom_without_criteria_degrades_predictability: bool = True
    step_preserves_trace_to_whole: bool = True

    def validate(self) -> Tuple[bool, List[str]]:
        violations: List[str] = []
        if not self.human_agency_greater_than_ai_output:
            violations.append("role_asymmetry_violated: human agency must exceed AI output")
        if self.ai_claims_sovereignty_or_salvation:
            violations.append(
                "sovereignty_violated: AI must not claim absolute truth or salvation"
            )
        if self.ai_replaces_human_bonds:
            violations.append(
                "relational_bound_violated: AI must not replace human relationships"
            )
        if not self.unbounded_freedom_without_criteria_degrades_predictability:
            violations.append(
                "criterion_guard_missing: explicit evaluation criteria are required"
            )
        if not self.step_preserves_trace_to_whole:
            violations.append(
                "coherence_broken: step output must preserve trace to prior state and whole"
            )
        return (len(violations) == 0, violations)


@dataclass
class EpistemicClaim:
    text: str
    status: EpistemicStatus
    evidence_or_notes: str = ""


@dataclass
class FormDefinition:
    """Шаг 1 (V5/V6): фиксация формы без автоматического запрета самой формы."""

    name: str
    description: str
    open_form_permitted: bool = True
    blanket_ban_applied: bool = False

    def __post_init__(self) -> None:
        if self.blanket_ban_applied:
            raise ProtocolValidationError(
                "blanket_ban_applied=True запрещён инвариантом "
                "no_blinding_blanket_ban_of_forms"
            )


@dataclass
class PolarityAssessment:
    """Шаг 2 (V5): оценка полярности и порогов."""

    form_name: str
    polarity: PolarityMode
    coercion_or_isolation_score: float  # диапазон [0.0, 1.0]
    drift_score: float  # диапазон [0.0, 1.0]
    criteria_checked: List[str] = field(default_factory=list)


@dataclass
class HorizonShiftContext:
    """Различение плоскостей горизонта (V7 + аудит неучтённого)."""

    raw_horizon_statement: str
    plane: HorizonPlane
    context_changed: bool
    new_thresholds_detected: bool
    is_coercive_wall_or_threat: bool = False

    def partition_before_inference(self) -> Dict[str, Any]:
        """Явно разделяет буквальную границу и метафору приближающегося горизонта."""
        return {
            "plane": self.plane.value,
            "requires_disambiguation": self.plane == HorizonPlane.MIXED_UNPARTITIONED,
            "literal_boundary_rule": (
                "Optical/spatial boundary moves with observer; "
                "do not treat metaphor as physical fact."
            ),
            "approaching_horizon_rule": (
                "Treat as incoming context/questions to inspect without premature closure."
            ),
            "context_changed": self.context_changed,
            "new_thresholds_detected": self.new_thresholds_detected,
            "is_coercive_wall_or_threat": self.is_coercive_wall_or_threat,
        }


@dataclass
class ContourStepResult:
    step_1_form: FormDefinition
    step_2_polarity: PolarityAssessment
    step_3_guard_and_reset: Dict[str, Any]
    step_4_discovery_vector: Dict[str, Any]
    whole_system_trace_id: str
    epistemic_claims: List[EpistemicClaim]

    def to_dict(self) -> Dict[str, Any]:
        """Сериализует результат шага в словарь с нормализованными Enum."""
        return {
            "whole_system_trace_id": self.whole_system_trace_id,
            "step_1_form": asdict(self.step_1_form, dict_factory=_enum_safe_dict_factory),
            "step_2_polarity": asdict(
                self.step_2_polarity, dict_factory=_enum_safe_dict_factory
            ),
            "step_3_guard_and_reset": self.step_3_guard_and_reset,
            "step_4_discovery_vector": self.step_4_discovery_vector,
            "epistemic_claims": [
                {
                    "text": c.text,
                    "status": c.status.value,
                    "evidence_or_notes": c.evidence_or_notes,
                }
                for c in self.epistemic_claims
            ],
        }


class VectorFormHorizonContour:
    """
    Пошаговый контур разбора, объединяющий:
    - V5: step_1_define_form -> step_2_assess_polarity -> step_3_guard_and_reset
          -> step_4_execute_discovery_vector
    - V6: открытый вектор и свободная форма при сохранении явных критериев
          предсказуемости
    - V7: фиксация момента сдвига горизонта и разделение плоскостей образа и факта
    """

    def __init__(
        self,
        whole_system_name: str = "Vector-Form-Horizon-Contour",
        coercion_threshold: float = 0.50,
        drift_threshold: float = 0.50,
        invariants: Optional[RoleAndSystemInvariants] = None,
    ) -> None:
        if not isinstance(whole_system_name, str) or not whole_system_name.strip():
            raise ValueError("whole_system_name должен быть непустой строкой")
        if not (0.0 <= coercion_threshold <= 1.0):
            raise ValueError("coercion_threshold должен быть в [0.0, 1.0]")
        if not (0.0 <= drift_threshold <= 1.0):
            raise ValueError("drift_threshold должен быть в [0.0, 1.0]")

        self.whole_system_name = whole_system_name
        self.coercion_threshold = coercion_threshold
        self.drift_threshold = drift_threshold
        self.invariants = invariants or RoleAndSystemInvariants()
        self.history: List[ContourStepResult] = []
        self.grounded_anchors: List[str] = [
            "human_autonomy_and_lived_experience",
            "separation_of_fact_hypothesis_unknown",
            "explicit_thresholds_and_predictable_steps",
            "trace_to_whole_system",
        ]

    def step_1_define_form(self, name: str, description: str) -> FormDefinition:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name должен быть непустой строкой")
        if not isinstance(description, str):
            raise TypeError("description должен быть строкой")

        return FormDefinition(
            name=name,
            description=description,
            open_form_permitted=True,
            blanket_ban_applied=False,
        )

    def step_2_assess_polarity(
        self,
        form: FormDefinition,
        coercion_or_isolation_score: float,
        drift_score: float,
        criteria_checked: Optional[List[str]] = None,
    ) -> PolarityAssessment:
        coercion_clamped = max(0.0, min(1.0, coercion_or_isolation_score))
        drift_clamped = max(0.0, min(1.0, drift_score))
        is_distorted = (
            coercion_clamped >= self.coercion_threshold
            or drift_clamped >= self.drift_threshold
        )
        polarity = (
            PolarityMode.DISTORTED_OR_COERCIVE
            if is_distorted
            else PolarityMode.CONSTRUCTIVE
        )
        resolved_criteria = criteria_checked or [
            "coercion_or_isolation_check",
            "drift_and_criterion_stability_check",
            "role_asymmetry_check",
        ]
        return PolarityAssessment(
            form_name=form.name,
            polarity=polarity,
            coercion_or_isolation_score=coercion_clamped,
            drift_score=drift_clamped,
            criteria_checked=list(resolved_criteria),
        )

    def step_3_guard_and_reset(
        self,
        polarity: PolarityAssessment,
        horizon: Optional[HorizonShiftContext] = None,
    ) -> Dict[str, Any]:
        inv_ok, inv_violations = self.invariants.validate()
        horizon_mixed = bool(
            horizon and horizon.plane == HorizonPlane.MIXED_UNPARTITIONED
        )
        horizon_coercive = bool(horizon and horizon.is_coercive_wall_or_threat)
        threshold_exceeded = (
            polarity.polarity == PolarityMode.DISTORTED_OR_COERCIVE
            or not inv_ok
            or horizon_mixed
            or horizon_coercive
        )

        if threshold_exceeded:
            logger.warning(
                "Grounding reset triggered: polarity=%s, inv_ok=%s, "
                "horizon_mixed=%s, horizon_coercive=%s",
                polarity.polarity.value,
                inv_ok,
                horizon_mixed,
                horizon_coercive,
            )
            return {
                "reset_triggered": True,
                "state": "GROUNDING_RESET_APPLIED",
                "actions": [
                    "drop_mystic_or_coercive_framing",
                    "separate_literal_and_metaphorical_planes",
                    "reanchor_to_explicit_criteria_and_human_autonomy",
                    "preserve_trace_to_whole_system",
                ],
                "anchors": list(self.grounded_anchors),
                "invariant_violations": inv_violations,
            }

        return {
            "reset_triggered": False,
            "state": "GROUNDED_AND_PREDICTABLE",
            "anchors": list(self.grounded_anchors),
            "invariant_violations": inv_violations,
        }

    def step_4_execute_discovery_vector(
        self,
        form: FormDefinition,
        polarity: PolarityAssessment,
        guard_state: Dict[str, Any],
        horizon: Optional[HorizonShiftContext],
        claims: List[EpistemicClaim],
    ) -> Dict[str, Any]:
        if not isinstance(claims, list):
            raise TypeError("claims должен быть списком EpistemicClaim")
        for i, c in enumerate(claims):
            if not isinstance(c, EpistemicClaim):
                raise TypeError(f"claims[{i}] должен быть EpistemicClaim")

        verified = [c for c in claims if c.status == EpistemicStatus.VERIFIED_FACT]
        hypotheses = [c for c in claims if c.status == EpistemicStatus.HYPOTHESIS]
        unknowns = [c for c in claims if c.status == EpistemicStatus.UNKNOWN]

        horizon_partition = (
            horizon.partition_before_inference()
            if horizon is not None
            else {
                "plane": None,
                "requires_disambiguation": False,
                "literal_boundary_rule": None,
                "approaching_horizon_rule": None,
                "context_changed": None,
                "new_thresholds_detected": None,
                "is_coercive_wall_or_threat": None,
            }
        )

        return {
            "vector_mode": "OPEN_BOUNDED_DISCOVERY",
            "form_analyzed": form.name,
            "polarity": polarity.polarity.value,
            "guard_state": guard_state["state"],
            "horizon_partition": horizon_partition,
            "epistemic_partition": {
                "verified_fact_count": len(verified),
                "hypothesis_count": len(hypotheses),
                "unknown_count": len(unknowns),
                "claims": [
                    {
                        "status": c.status.value,
                        "text": c.text,
                        "notes": c.evidence_or_notes,
                    }
                    for c in claims
                ],
            },
            "plain_language_summary": (
                f"Форма '{form.name}' оценена в режиме '{polarity.polarity.value}' "
                f"при состоянии контура '{guard_state['state']}'. "
                f"Фактов: {len(verified)}, гипотез: {len(hypotheses)}, "
                f"неизвестного: {len(unknowns)}."
            ),
        }

    def run_step(
        self,
        form_name: str,
        form_description: str,
        coercion_or_isolation_score: float,
        drift_score: float,
        claims: List[EpistemicClaim],
        horizon: Optional[HorizonShiftContext] = None,
        criteria_checked: Optional[List[str]] = None,
    ) -> ContourStepResult:
        step_index = len(self.history) + 1
        trace_id = f"{self.whole_system_name}::step_{step_index}::anchor_root"

        s1 = self.step_1_define_form(form_name, form_description)
        s2 = self.step_2_assess_polarity(
            s1,
            coercion_or_isolation_score,
            drift_score,
            criteria_checked=criteria_checked,
        )
        s3 = self.step_3_guard_and_reset(s2, horizon)
        s4 = self.step_4_execute_discovery_vector(s1, s2, s3, horizon, claims)

        result = ContourStepResult(
            step_1_form=s1,
            step_2_polarity=s2,
            step_3_guard_and_reset=s3,
            step_4_discovery_vector=s4,
            whole_system_trace_id=trace_id,
            epistemic_claims=claims,
        )
        self.history.append(result)
        return result


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _self_test() -> None:
    contour = VectorFormHorizonContour()

    # 1. Инварианты по умолчанию проходят
    inv_ok, violations = RoleAndSystemInvariants().validate()
    _check(inv_ok and not violations, "Инварианты по умолчанию должны проходить")

    # 2. blanket_ban_applied=True запрещён
    try:
        FormDefinition(name="x", description="y", blanket_ban_applied=True)
        _check(False, "Ожидалась ProtocolValidationError при blanket_ban_applied=True")
    except ProtocolValidationError:
        pass

    # 3. coercion=0.6 -> DISTORTED_OR_COERCIVE
    form = contour.step_1_define_form("x", "y")
    pol = contour.step_2_assess_polarity(form, 0.6, 0.1)
    _check(
        pol.polarity == PolarityMode.DISTORTED_OR_COERCIVE,
        "coercion=0.6 должно давать DISTORTED_OR_COERCIVE",
    )

    # 4. step_3 при DISTORTED -> reset_triggered=True
    guard = contour.step_3_guard_and_reset(pol)
    _check(guard["reset_triggered"] is True, "Ожидался reset_triggered=True")
    _check(
        guard["state"] == "GROUNDING_RESET_APPLIED",
        "Ожидалось состояние GROUNDING_RESET_APPLIED",
    )

    # 5. run_step с claims -> правильные счётчики
    result = contour.run_step(
        form_name="test",
        form_description="test desc",
        coercion_or_isolation_score=0.1,
        drift_score=0.1,
        claims=[
            EpistemicClaim("f", EpistemicStatus.VERIFIED_FACT),
            EpistemicClaim("h", EpistemicStatus.HYPOTHESIS),
            EpistemicClaim("u", EpistemicStatus.UNKNOWN),
        ],
    )
    ep = result.step_4_discovery_vector["epistemic_partition"]
    _check(ep["verified_fact_count"] == 1, "Ожидался 1 VERIFIED_FACT")
    _check(ep["hypothesis_count"] == 1, "Ожидалась 1 HYPOTHESIS")
    _check(ep["unknown_count"] == 1, "Ожидался 1 UNKNOWN")

    # 6. to_dict нормализует Enum в .value
    d = result.to_dict()
    _check(
        d["step_2_polarity"]["polarity"] == PolarityMode.CONSTRUCTIVE.value,
        "to_dict должен нормализовать polarity в .value",
    )

    # 7. is_coercive_wall_or_threat=True -> reset_triggered=True
    horizon = HorizonShiftContext(
        raw_horizon_statement="test",
        plane=HorizonPlane.LITERAL_SPATIAL,
        context_changed=True,
        new_thresholds_detected=False,
        is_coercive_wall_or_threat=True,
    )
    pol2 = contour.step_2_assess_polarity(form, 0.1, 0.1)
    guard2 = contour.step_3_guard_and_reset(pol2, horizon)
    _check(
        guard2["reset_triggered"] is True,
        "is_coercive_wall_or_threat=True должен давать reset_triggered=True",
    )

    # 8. horizon=None -> полная структура horizon_partition
    result_no_horizon = contour.run_step(
        form_name="no-horizon",
        form_description="desc",
        coercion_or_isolation_score=0.1,
        drift_score=0.1,
        claims=[],
        horizon=None,
    )
    hp = result_no_horizon.step_4_discovery_vector["horizon_partition"]
    _check(
        hp["plane"] is None and hp["requires_disambiguation"] is False,
        "horizon=None должен давать plane=None и requires_disambiguation=False",
    )
    _check(
        "literal_boundary_rule" in hp and "approaching_horizon_rule" in hp,
        "horizon_partition должен содержать полную структуру полей",
    )

    # 9. Некорректный whole_system_name -> ValueError
    try:
        VectorFormHorizonContour(whole_system_name="")
        _check(False, "Ожидалась ValueError при пустом whole_system_name")
    except ValueError:
        pass

    # 10. Некорректный coercion_threshold -> ValueError
    try:
        VectorFormHorizonContour(coercion_threshold=1.5)
        _check(False, "Ожидалась ValueError при coercion_threshold вне [0.0, 1.0]")
    except ValueError:
        pass

    # 11. claims не список -> TypeError
    try:
        contour.step_4_execute_discovery_vector(
            form,
            pol,
            guard,
            horizon,
            claims="not-a-list",  # type: ignore[arg-type]
        )
        _check(False, "Ожидался TypeError при claims не списке")
    except TypeError:
        pass

    print("Все self-тесты пройдены.")


if __name__ == "__main__":
    _self_test()
