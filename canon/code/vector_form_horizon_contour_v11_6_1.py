"""
vector_form_horizon_contour_v11_6.py

V11.6 — согласованная сборка. Шаг 1.1.

Семь исправлений приёмки:
1. MappingResult.__post_init__ — только внутренние инварианты (типы,
   биекция, confidence, дубли в unresolved). Overlap/неизвестные ID/
   полнота — в _validate_mapping_against_models.
2. _validate_mapping_against_models проверяет:
   - ключи/значения mapping из A/B;
   - неизвестные ID в unresolved (нет в A/B);
   - биекцию;
   - overlap unresolved ↔ mapping;
   - полноту unresolved_a == A.elements - mapping.keys(),
     unresolved_b == B.elements - mapping.values().
3. _hungarian_with_dummies параметризован unmatched_a_cost и
   unmatched_b_cost (асимметрия задокументирована).
4. _check_structural_contradiction — Counter для кратных рёбер:
   потребляет прямые B по одному; при излишке A ищет обратное.
5. UNKNOWN сохраняет partial_contradictions (в т.ч. structural с учётом
   кратности).
6. Валидация числовых параметров: cost_threshold, max_hungarian_size,
   mapping_confidence_threshold, unmatched_a_cost, unmatched_b_cost.
7. ComparisonReport.__post_init__ валидирует согласованность:
   is_isomorphic=True → mapping без unresolved; PASS → checked_pairs > 0.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import (
    Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple,
)

from vector_form_horizon_contour_v11_5 import (
    ConstraintKind,
    ConstraintSet,
    DeltaKind,
    Element,
    ElementRole,
    Relation,
    RelationKind,
    StateDelta,
    StructuralModel,
    TemporalStructure,
    Transition,
    TrivialityReport,
)


# ===========================================================================
# Глубокая заморозка
# ===========================================================================

def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _unfreeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unfreeze(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze(v) for v in value]
    return value


# ===========================================================================
# MappingResult — только внутренние инварианты
# ===========================================================================

@dataclass(frozen=True)
class MappingResult:
    mapping: Mapping[str, str]
    confidence: float
    unresolved_a: Tuple[str, ...]
    unresolved_b: Tuple[str, ...]
    method: str
    cost_summary: str

    def __post_init__(self) -> None:
        if not isinstance(self.mapping, Mapping):
            raise TypeError(
                f"mapping должен быть Mapping, не {type(self.mapping).__name__}"
            )
        if not isinstance(self.mapping, MappingProxyType):
            object.__setattr__(
                self, "mapping", MappingProxyType(dict(self.mapping)),
            )
        for k, v in self.mapping.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(
                    f"mapping: ключ {k!r} должен быть непустой строкой"
                )
            if not isinstance(v, str) or not v.strip():
                raise ValueError(
                    f"mapping: значение {v!r} для {k!r} должно быть "
                    "непустой строкой"
                )
        if len(set(self.mapping.values())) != len(self.mapping):
            raise ValueError("mapping не является биекцией: дубли в values")
        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
        ):
            raise TypeError(
                f"confidence должен быть float, "
                f"не {type(self.confidence).__name__}"
            )
        if not math.isfinite(self.confidence):
            raise ValueError(f"confidence должен быть finite: {self.confidence}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence в [0,1]: {self.confidence}")
        for name in ("unresolved_a", "unresolved_b"):
            val = getattr(self, name)
            if not isinstance(val, tuple):
                object.__setattr__(self, name, tuple(val))
                val = getattr(self, name)
            for item in val:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"{name}: элемент {item!r} должен быть непустой строкой"
                    )
            if len(set(val)) != len(val):
                raise ValueError(f"{name}: содержит дубли")
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("method должен быть непустой строкой")
        if not isinstance(self.cost_summary, str) or not self.cost_summary.strip():
            raise ValueError("cost_summary должен быть непустой строкой")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mapping": dict(self.mapping),
            "confidence": self.confidence,
            "unresolved_a": list(self.unresolved_a),
            "unresolved_b": list(self.unresolved_b),
            "method": self.method,
            "cost_summary": self.cost_summary,
        }

    def mapped_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(self.mapping.items())


# ===========================================================================
# Валидация mapping против моделей
# ===========================================================================

def _validate_mapping_against_models(
    mapping: MappingResult,
    a: StructuralModel,
    b: StructuralModel,
) -> None:
    a_ids = {e.element_id for e in a.elements}
    b_ids = {e.element_id for e in b.elements}

    extra_keys = set(mapping.mapping.keys()) - a_ids
    if extra_keys:
        raise ValueError(
            f"mapping содержит ключи не из A: {sorted(extra_keys)}"
        )
    extra_values = set(mapping.mapping.values()) - b_ids
    if extra_values:
        raise ValueError(
            f"mapping содержит значения не из B: {sorted(extra_values)}"
        )

    # Неизвестные ID в unresolved — до проверки полноты.
    unknown_a = set(mapping.unresolved_a) - a_ids
    if unknown_a:
        raise ValueError(
            f"unresolved_a содержит неизвестные ID (нет в A): "
            f"{sorted(unknown_a)}"
        )
    unknown_b = set(mapping.unresolved_b) - b_ids
    if unknown_b:
        raise ValueError(
            f"unresolved_b содержит неизвестные ID (нет в B): "
            f"{sorted(unknown_b)}"
        )

    if len(set(mapping.mapping.values())) != len(mapping.mapping):
        raise ValueError("mapping не является биекцией: дубли в values")

    overlap_a = set(mapping.unresolved_a) & set(mapping.mapping.keys())
    if overlap_a:
        raise ValueError(
            f"unresolved_a пересекается с ключами mapping: "
            f"{sorted(overlap_a)}"
        )
    overlap_b = set(mapping.unresolved_b) & set(mapping.mapping.values())
    if overlap_b:
        raise ValueError(
            f"unresolved_b пересекается со значениями mapping: "
            f"{sorted(overlap_b)}"
        )

    unmapped_a = a_ids - set(mapping.mapping.keys())
    if set(mapping.unresolved_a) != unmapped_a:
        raise ValueError(
            f"unresolved_a не согласован с mapping: "
            f"ожидалось {sorted(unmapped_a)}, "
            f"получено {sorted(set(mapping.unresolved_a))}"
        )
    unmapped_b = b_ids - set(mapping.mapping.values())
    if set(mapping.unresolved_b) != unmapped_b:
        raise ValueError(
            f"unresolved_b не согласован с mapping: "
            f"ожидалось {sorted(unmapped_b)}, "
            f"получено {sorted(set(mapping.unresolved_b))}"
        )


# ===========================================================================
# ContradictionStatus, EvidenceRef, ContradictionsDetails
# ===========================================================================

class ContradictionStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EvidenceRef:
    kind: str
    ref_id: str
    model_id: str
    extra: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
    )

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("EvidenceRef.kind обязателен")
        if not self.ref_id.strip():
            raise ValueError("EvidenceRef.ref_id обязателен")
        if not self.model_id.strip():
            raise ValueError("EvidenceRef.model_id обязателен")
        if not isinstance(self.extra, MappingProxyType):
            object.__setattr__(self, "extra", _freeze(dict(self.extra)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "ref_id": self.ref_id,
            "model_id": self.model_id,
            "extra": _unfreeze(self.extra),
        }

    def __str__(self) -> str:
        return f"{self.kind}:{self.ref_id}@{self.model_id}"


@dataclass(frozen=True)
class ContradictionsDetails:
    status: Optional[str]
    contradictions: Tuple[Any, ...]
    count: int
    checked_pairs: int
    partial_contradictions: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in (None, "pass", "fail", "unknown"):
            raise ValueError(f"status: {self.status!r}")
        if not isinstance(self.contradictions, tuple):
            object.__setattr__(
                self, "contradictions", tuple(self.contradictions),
            )
        if not isinstance(self.partial_contradictions, tuple):
            object.__setattr__(
                self, "partial_contradictions",
                tuple(self.partial_contradictions),
            )
        if self.status == "pass" and self.count != 0:
            raise ValueError("PASS требует count=0")
        if self.status == "fail" and self.count <= 0:
            raise ValueError("FAIL требует count > 0")
        if self.status == "unknown" and self.count != 0:
            raise ValueError("UNKNOWN требует count=0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "contradictions": [
                c.to_dict() if hasattr(c, "to_dict") else c
                for c in self.contradictions
            ],
            "count": self.count,
            "checked_pairs": self.checked_pairs,
            "partial_contradictions": [
                c.to_dict() if hasattr(c, "to_dict") else c
                for c in self.partial_contradictions
            ],
        }


# ===========================================================================
# Details
# ===========================================================================

@dataclass(frozen=True)
class TopologyDetails:
    elements_a: int
    elements_b: int
    relations_a: int
    relations_b: int
    relation_kind_overlap: Tuple[str, ...]
    is_isomorphic: bool


@dataclass(frozen=True)
class SequenceDetails:
    sequence_a: Tuple[Optional[str], ...]
    sequence_b: Tuple[Optional[str], ...]
    edit_distance: int
    lcs_length: int
    is_universal: bool
    universal_reason: str


@dataclass(frozen=True)
class TransitionPair:
    a_id: str
    b_id: str
    kind_a: str
    kind_b: str
    is_inversion: bool


@dataclass(frozen=True)
class TransitionDetails:
    matched_kinds: Tuple[str, ...]
    inversions: Tuple[TransitionPair, ...]
    magnitude_difference: float


@dataclass(frozen=True)
class TemporalDetails:
    sequential_match: bool
    periodic_match: bool
    absolute_interval_distance: float
    relative_interval_distance: float
    shape_similarity: float
    period_ratio_difference: Optional[float]
    scale_ratio: Optional[float]


@dataclass(frozen=True)
class ConstraintsDetails:
    compatible_kinds: Tuple[str, ...]
    incompatible_kinds: Tuple[str, ...]
    unknown_kinds: Tuple[str, ...]


# ===========================================================================
# ComparisonReport
# ===========================================================================

@dataclass(frozen=True)
class ComparisonReport:
    model_a: str
    model_b: str

    mapping: MappingResult

    topology: float
    sequence: float
    transition: float
    temporal: float
    constraints: float
    contradictions: Optional[float]

    topology_details: TopologyDetails
    sequence_details: SequenceDetails
    transition_details: TransitionDetails
    temporal_details: TemporalDetails
    constraints_details: ConstraintsDetails
    contradictions_details: ContradictionsDetails
    triviality: TrivialityReport

    def __post_init__(self) -> None:
        for name in (
            "topology", "sequence", "transition", "temporal", "constraints",
        ):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise TypeError(f"{name} должен быть float")
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} в [0,1]: {val}")
        if self.contradictions is not None:
            if (
                not isinstance(self.contradictions, (int, float))
                or isinstance(self.contradictions, bool)
            ):
                raise TypeError("contradictions должен быть float или None")
            if not (0.0 <= self.contradictions <= 1.0):
                raise ValueError(
                    f"contradictions в [0,1]: {self.contradictions}"
                )
        if not isinstance(self.mapping, MappingResult):
            raise TypeError(
                f"mapping должен быть MappingResult, "
                f"не {type(self.mapping).__name__}"
            )
        status = self.contradictions_details.status
        if status == "unknown" and self.contradictions is not None:
            raise ValueError("status=unknown требует contradictions=None")
        if status in ("pass", "fail") and self.contradictions is None:
            raise ValueError(
                f"status={status!r} требует contradictions не None"
            )
        if self.topology_details.is_isomorphic:
            if self.mapping.unresolved_a or self.mapping.unresolved_b:
                raise ValueError(
                    "is_isomorphic=True, но mapping имеет unresolved — "
                    "несогласованность"
                )
        if status == "pass" and self.contradictions_details.checked_pairs == 0:
            raise ValueError(
                "PASS требует checked_pairs > 0"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "mapping": self.mapping.to_dict(),
            "topology": self.topology,
            "sequence": self.sequence,
            "transition": self.transition,
            "temporal": self.temporal,
            "constraints": self.constraints,
            "contradictions": self.contradictions,
            "triviality": {
                "is_trivial": self.triviality.is_trivial,
                "reasons": list(self.triviality.reasons),
            },
        }


# ===========================================================================
# StructuralMappingEngine
# ===========================================================================

@dataclass(frozen=True)
class _ElementFeatures:
    element_id: str
    role: ElementRole
    in_degree: int
    out_degree: int
    in_relation_kinds: FrozenSet[RelationKind]
    out_relation_kinds: FrozenSet[RelationKind]
    ordinal: Optional[int]
    magnitude: Optional[float]


def _extract_features(model: StructuralModel) -> Dict[str, _ElementFeatures]:
    in_kinds: Dict[str, Set[RelationKind]] = defaultdict(set)
    out_kinds: Dict[str, Set[RelationKind]] = defaultdict(set)
    in_deg: Dict[str, int] = defaultdict(int)
    out_deg: Dict[str, int] = defaultdict(int)
    for r in model.relations:
        out_kinds[r.source].add(r.kind)
        in_kinds[r.target].add(r.kind)
        out_deg[r.source] += 1
        in_deg[r.target] += 1
    result = {}
    for e in model.elements:
        result[e.element_id] = _ElementFeatures(
            element_id=e.element_id,
            role=e.role,
            in_degree=in_deg[e.element_id],
            out_degree=out_deg[e.element_id],
            in_relation_kinds=frozenset(in_kinds[e.element_id]),
            out_relation_kinds=frozenset(out_kinds[e.element_id]),
            ordinal=e.ordinal,
            magnitude=e.magnitude,
        )
    return result


def _cost_pair(a: _ElementFeatures, b: _ElementFeatures) -> float:
    cost = 0.0
    if a.role != b.role:
        cost += 2.0
    max_in = max(a.in_degree, b.in_degree, 1)
    cost += abs(a.in_degree - b.in_degree) / max_in
    max_out = max(a.out_degree, b.out_degree, 1)
    cost += abs(a.out_degree - b.out_degree) / max_out
    if a.in_relation_kinds or b.in_relation_kinds:
        union = a.in_relation_kinds | b.in_relation_kinds
        inter = a.in_relation_kinds & b.in_relation_kinds
        cost += 1.0 - len(inter) / len(union)
    if a.out_relation_kinds or b.out_relation_kinds:
        union = a.out_relation_kinds | b.out_relation_kinds
        inter = a.out_relation_kinds & b.out_relation_kinds
        cost += 1.0 - len(inter) / len(union)
    if a.ordinal is not None and b.ordinal is not None:
        max_ord = max(a.ordinal, b.ordinal, 1)
        cost += 0.5 * abs(a.ordinal - b.ordinal) / max_ord
    if a.magnitude is not None and b.magnitude is not None:
        cost += 0.5 * abs(a.magnitude - b.magnitude)
    return cost


def _hungarian_square(cost_matrix: List[List[float]]) -> List[int]:
    n = len(cost_matrix)
    if n == 0:
        return []
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost_matrix[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def _hungarian_with_dummies(
    cost_matrix: List[List[float]],
    *,
    unmatched_a_cost: float = 1e9,
    unmatched_b_cost: float = 1e9,
) -> List[int]:
    for name, val in (
        ("unmatched_a_cost", unmatched_a_cost),
        ("unmatched_b_cost", unmatched_b_cost),
    ):
        if (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
        ):
            raise TypeError(
                f"{name} должен быть float, не {type(val).__name__}"
            )
        if not math.isfinite(val):
            raise ValueError(f"{name} должен быть finite: {val}")
        if val < 0:
            raise ValueError(f"{name} должен быть >= 0, получено {val}")
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    size = max(n, m)
    square = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            square[i][j] = cost_matrix[i][j]
    for i in range(n):
        for j in range(m, size):
            square[i][j] = unmatched_a_cost
    for i in range(n, size):
        for j in range(m):
            square[i][j] = unmatched_b_cost
    for i in range(n, size):
        for j in range(m, size):
            square[i][j] = 0.0
    assignment_full = _hungarian_square(square)
    assignment = [-1] * n
    for i in range(n):
        j = assignment_full[i]
        if j < m:
            assignment[i] = j
    return assignment


def _greedy(cost_matrix: List[List[float]]) -> List[int]:
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    pairs = [(cost_matrix[i][j], i, j) for i in range(n) for j in range(m)]
    pairs.sort(key=lambda x: x[0])
    assignment = [-1] * n
    used_cols: Set[int] = set()
    for cost, i, j in pairs:
        if assignment[i] != -1 or j in used_cols:
            continue
        assignment[i] = j
        used_cols.add(j)
    return assignment


class StructuralMappingEngine:
    def __init__(
        self, *, cost_threshold: float = 3.0,
        max_hungarian_size: int = 50,
    ) -> None:
        if (
            not isinstance(cost_threshold, (int, float))
            or isinstance(cost_threshold, bool)
        ):
            raise TypeError(
                f"cost_threshold должен быть float, "
                f"не {type(cost_threshold).__name__}"
            )
        if not math.isfinite(cost_threshold):
            raise ValueError(
                f"cost_threshold должен быть finite: {cost_threshold}"
            )
        if cost_threshold <= 0:
            raise ValueError(
                f"cost_threshold должен быть > 0, получено {cost_threshold}"
            )
        if (
            not isinstance(max_hungarian_size, int)
            or isinstance(max_hungarian_size, bool)
        ):
            raise TypeError(
                f"max_hungarian_size должен быть int, "
                f"не {type(max_hungarian_size).__name__}"
            )
        if max_hungarian_size < 1:
            raise ValueError(
                f"max_hungarian_size должен быть >= 1, "
                f"получено {max_hungarian_size}"
            )
        self.cost_threshold = cost_threshold
        self.max_hungarian_size = max_hungarian_size

    def map(self, a: StructuralModel, b: StructuralModel) -> MappingResult:
        fa = _extract_features(a)
        fb = _extract_features(b)
        a_ids = sorted(fa.keys())
        b_ids = sorted(fb.keys())
        n, m = len(a_ids), len(b_ids)
        if n == 0 or m == 0:
            return MappingResult(
                mapping={}, confidence=0.0,
                unresolved_a=tuple(a_ids), unresolved_b=tuple(b_ids),
                method="none", cost_summary="пустая модель",
            )
        cost_matrix = [
            [_cost_pair(fa[aid], fb[bid]) for bid in b_ids]
            for aid in a_ids
        ]
        if max(n, m) <= self.max_hungarian_size:
            assignment = _hungarian_with_dummies(cost_matrix)
            method = "hungarian"
        else:
            assignment = _greedy(cost_matrix)
            method = "greedy"
        mapping: Dict[str, str] = {}
        mapped_costs: List[float] = []
        mapped_b: Set[str] = set()
        for i, j in enumerate(assignment):
            if j == -1:
                continue
            cost = cost_matrix[i][j]
            if cost >= self.cost_threshold:
                continue
            mapping[a_ids[i]] = b_ids[j]
            mapped_costs.append(cost)
            mapped_b.add(b_ids[j])
        unresolved_a = tuple(aid for aid in a_ids if aid not in mapping)
        unresolved_b = tuple(bid for bid in b_ids if bid not in mapped_b)
        if mapped_costs:
            avg_cost = sum(mapped_costs) / len(mapped_costs)
            confidence = max(0.0, 1.0 - avg_cost / self.cost_threshold)
        else:
            confidence = 0.0
        summary = (
            f"method={method}, pairs={len(mapping)}, "
            f"avg_cost={sum(mapped_costs)/max(len(mapped_costs),1):.2f}, "
            f"unresolved_a={len(unresolved_a)}, "
            f"unresolved_b={len(unresolved_b)}"
        )
        return MappingResult(
            mapping=mapping, confidence=confidence,
            unresolved_a=unresolved_a, unresolved_b=unresolved_b,
            method=method, cost_summary=summary,
        )


# ===========================================================================
# ContradictionEngine
# ===========================================================================

class ContradictionKind(str, Enum):
    INVERSION = "inversion"
    ORDER_VIOLATION = "order_violation"
    INCOMPATIBLE_TRANSITION = "incompatible_transition"
    STRUCTURAL_CONTRADICTION = "structural_contradiction"


@dataclass(frozen=True)
class Contradiction:
    contradiction_id: str
    kind: ContradictionKind
    a_evidence: Tuple[EvidenceRef, ...]
    b_evidence: Tuple[EvidenceRef, ...]
    description: str
    severity: float
    confidence: float

    def __post_init__(self) -> None:
        if not self.contradiction_id.strip():
            raise ValueError("contradiction_id обязателен")
        if not self.description.strip():
            raise ValueError("description обязателен")
        if not (0.0 <= self.severity <= 1.0):
            raise ValueError(f"severity в [0,1]: {self.severity}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence в [0,1]: {self.confidence}")
        if not isinstance(self.a_evidence, tuple):
            object.__setattr__(self, "a_evidence", tuple(self.a_evidence))
        if not isinstance(self.b_evidence, tuple):
            object.__setattr__(self, "b_evidence", tuple(self.b_evidence))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contradiction_id": self.contradiction_id,
            "kind": self.kind.value,
            "a_evidence": [e.to_dict() for e in self.a_evidence],
            "b_evidence": [e.to_dict() for e in self.b_evidence],
            "description": self.description,
            "severity": self.severity,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ContradictionReport:
    status: ContradictionStatus
    contradictions: Tuple[Contradiction, ...]
    by_kind: Mapping[ContradictionKind, Tuple[str, ...]]
    count: int
    checked_pairs: int
    overall_score: Optional[float]
    mapping_confidence: float
    summary: str
    partial_contradictions: Tuple[Contradiction, ...] = ()

    def __post_init__(self) -> None:
        if self.overall_score is not None:
            if not (0.0 <= self.overall_score <= 1.0):
                raise ValueError(
                    f"overall_score в [0,1]: {self.overall_score}"
                )
        if self.status == ContradictionStatus.UNKNOWN:
            if self.overall_score is not None:
                raise ValueError("UNKNOWN не должен иметь overall_score")
        if self.status == ContradictionStatus.PASS:
            if self.count != 0:
                raise ValueError(f"PASS требует count=0, получено {self.count}")
            if self.overall_score != 0.0:
                raise ValueError("PASS требует overall_score=0.0")
        if self.status == ContradictionStatus.FAIL:
            if self.count == 0:
                raise ValueError("FAIL требует count > 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "contradictions": [c.to_dict() for c in self.contradictions],
            "by_kind": {k.value: list(v) for k, v in self.by_kind.items()},
            "count": self.count,
            "checked_pairs": self.checked_pairs,
            "overall_score": self.overall_score,
            "mapping_confidence": self.mapping_confidence,
            "summary": self.summary,
            "partial_contradictions": [
                c.to_dict() for c in self.partial_contradictions
            ],
        }

    def for_kind(self, kind: ContradictionKind) -> Tuple[Contradiction, ...]:
        return tuple(c for c in self.contradictions if c.kind == kind)


_OPPOSITE_DIRECTIONS = {
    ("increase", "decrease"),
    ("decrease", "increase"),
}


def _ref_transition(t: Transition, model_id: str) -> EvidenceRef:
    return EvidenceRef(
        kind="transition", ref_id=t.transition_id, model_id=model_id,
        extra={
            "order": t.order, "kind": t.delta.kind.value,
            "derived_direction": t.delta.derived_direction,
            "from_element": t.from_element, "to_element": t.to_element,
        },
    )


def _ref_relation(r: Relation, model_id: str) -> EvidenceRef:
    return EvidenceRef(
        kind="relation", ref_id=r.relation_id, model_id=model_id,
        extra={"source": r.source, "target": r.target, "kind": r.kind.value},
    )


def _map_transitions_by_elements(
    a: StructuralModel, b: StructuralModel, mapping: Mapping[str, str],
) -> List[Tuple[Transition, Transition]]:
    b_by_endpoints: Dict[Tuple[str, str], List[Transition]] = defaultdict(list)
    for tb in sorted(b.transitions, key=lambda x: x.order):
        b_by_endpoints[(tb.from_element, tb.to_element)].append(tb)
    consumed: Dict[Tuple[str, str], int] = defaultdict(int)
    pairs: List[Tuple[Transition, Transition]] = []
    for ta in sorted(a.transitions, key=lambda x: x.order):
        mapped_from = mapping.get(ta.from_element)
        mapped_to = mapping.get(ta.to_element)
        if mapped_from is None or mapped_to is None:
            continue
        key = (mapped_from, mapped_to)
        tb_list = b_by_endpoints.get(key, [])
        idx = consumed[key]
        if idx >= len(tb_list):
            continue
        tb = tb_list[idx]
        consumed[key] += 1
        pairs.append((ta, tb))
    return pairs


class ContradictionEngine:
    def __init__(
        self, *, mapping_confidence_threshold: float = 0.5,
    ) -> None:
        if (
            not isinstance(mapping_confidence_threshold, (int, float))
            or isinstance(mapping_confidence_threshold, bool)
        ):
            raise TypeError(
                f"mapping_confidence_threshold должен быть float, "
                f"не {type(mapping_confidence_threshold).__name__}"
            )
        if not math.isfinite(mapping_confidence_threshold):
            raise ValueError(
                f"mapping_confidence_threshold должен быть finite: "
                f"{mapping_confidence_threshold}"
            )
        if not (0.0 <= mapping_confidence_threshold <= 1.0):
            raise ValueError(
                f"mapping_confidence_threshold в [0,1]: "
                f"{mapping_confidence_threshold}"
            )
        self.mapping_confidence_threshold = mapping_confidence_threshold

    def find_contradictions(
        self,
        a: StructuralModel,
        b: StructuralModel,
        *,
        mapping: Optional[MappingResult] = None,
    ) -> ContradictionReport:
        if mapping is None:
            mapping = StructuralMappingEngine().map(a, b)

        elem_mapping = dict(mapping.mapping)
        pairs = _map_transitions_by_elements(a, b, elem_mapping)
        checked_pairs = len(pairs)

        all_c: List[Contradiction] = []
        if checked_pairs > 0:
            all_c.extend(self._check_inversion(a, b, pairs))
            all_c.extend(self._check_order_violation(a, b, pairs))
            all_c.extend(self._check_incompatible_transition(a, b, pairs))
            all_c.extend(self._check_structural_contradiction(
                a, b, elem_mapping,
            ))

        seen: Set[str] = set()
        unique: List[Contradiction] = []
        for c in all_c:
            if c.contradiction_id in seen:
                continue
            seen.add(c.contradiction_id)
            unique.append(c)

        by_kind: Dict[ContradictionKind, List[str]] = {
            k: [] for k in ContradictionKind
        }
        for c in unique:
            by_kind[c.kind].append(c.contradiction_id)

        if mapping.confidence < self.mapping_confidence_threshold:
            return ContradictionReport(
                status=ContradictionStatus.UNKNOWN,
                contradictions=(),
                by_kind={k: () for k in ContradictionKind},
                count=0, checked_pairs=checked_pairs, overall_score=None,
                mapping_confidence=mapping.confidence,
                summary=(
                    f"UNKNOWN: mapping confidence={mapping.confidence:.2f} < "
                    f"{self.mapping_confidence_threshold}; "
                    f"partial_contradictions={len(unique)}"
                ),
                partial_contradictions=tuple(unique),
            )

        total_elements = len(a.elements) + len(b.elements)
        covered = len(mapping.mapping) * 2
        if total_elements > 0 and covered / total_elements < 0.5:
            return ContradictionReport(
                status=ContradictionStatus.UNKNOWN,
                contradictions=(),
                by_kind={k: () for k in ContradictionKind},
                count=0, checked_pairs=checked_pairs, overall_score=None,
                mapping_confidence=mapping.confidence,
                summary=(
                    f"UNKNOWN: mapping покрывает {covered}/{total_elements} "
                    f"(< 50%); partial_contradictions={len(unique)}"
                ),
                partial_contradictions=tuple(unique),
            )

        if checked_pairs == 0:
            return ContradictionReport(
                status=ContradictionStatus.UNKNOWN,
                contradictions=(),
                by_kind={k: () for k in ContradictionKind},
                count=0, checked_pairs=0, overall_score=None,
                mapping_confidence=mapping.confidence,
                summary="UNKNOWN: checked_pairs=0",
                partial_contradictions=(),
            )

        if not unique:
            return ContradictionReport(
                status=ContradictionStatus.PASS,
                contradictions=(),
                by_kind={k: tuple(v) for k, v in by_kind.items()},
                count=0, checked_pairs=checked_pairs, overall_score=0.0,
                mapping_confidence=mapping.confidence,
                summary=(
                    f"PASS: checked_pairs={checked_pairs}, нет противоречий"
                ),
            )

        total_weight = sum(c.severity * c.confidence for c in unique)
        overall = (
            min(1.0, total_weight / checked_pairs) if checked_pairs > 0 else None
        )
        return ContradictionReport(
            status=ContradictionStatus.FAIL,
            contradictions=tuple(unique),
            by_kind={k: tuple(v) for k, v in by_kind.items()},
            count=len(unique),
            checked_pairs=checked_pairs,
            overall_score=overall,
            mapping_confidence=mapping.confidence,
            summary=f"FAIL: count={len(unique)}, checked_pairs={checked_pairs}",
        )

    @staticmethod
    def _check_inversion(a, b, pairs):
        result = []
        for ta, tb in pairs:
            da = ta.delta.derived_direction
            db = tb.delta.derived_direction
            if da is None or db is None:
                continue
            if (da, db) not in _OPPOSITE_DIRECTIONS:
                continue
            result.append(Contradiction(
                contradiction_id=f"inv_{ta.transition_id}_{tb.transition_id}",
                kind=ContradictionKind.INVERSION,
                a_evidence=(_ref_transition(ta, a.model_id),),
                b_evidence=(_ref_transition(tb, b.model_id),),
                description=f"Инверсия: A={da}, B={db}",
                severity=0.7, confidence=1.0,
            ))
        return result

    @staticmethod
    def _check_order_violation(a, b, pairs):
        result = []
        a_to_b = {ta.transition_id: tb for ta, tb in pairs}
        a_by_id = {t.transition_id: t for t in a.transitions}
        a_ids = list(a_to_b.keys())
        for i in range(len(a_ids)):
            for j in range(i + 1, len(a_ids)):
                aid1, aid2 = a_ids[i], a_ids[j]
                ta1, ta2 = a_by_id[aid1], a_by_id[aid2]
                tb1, tb2 = a_to_b[aid1], a_to_b[aid2]
                if (ta1.order < ta2.order) != (tb1.order < tb2.order):
                    result.append(Contradiction(
                        contradiction_id=f"ord_{aid1}_{aid2}",
                        kind=ContradictionKind.ORDER_VIOLATION,
                        a_evidence=(
                            _ref_transition(ta1, a.model_id),
                            _ref_transition(ta2, a.model_id),
                        ),
                        b_evidence=(
                            _ref_transition(tb1, b.model_id),
                            _ref_transition(tb2, b.model_id),
                        ),
                        description=(
                            f"Порядок разный: A: {aid1}({ta1.order}) vs "
                            f"{aid2}({ta2.order}); B: {tb1.transition_id}"
                            f"({tb1.order}) vs {tb2.transition_id}({tb2.order})"
                        ),
                        severity=0.6, confidence=1.0,
                    ))
        return result

    @staticmethod
    def _check_incompatible_transition(a, b, pairs):
        result = []
        for ta, tb in pairs:
            if ta.delta.kind == tb.delta.kind:
                continue
            result.append(Contradiction(
                contradiction_id=f"inc_{ta.transition_id}_{tb.transition_id}",
                kind=ContradictionKind.INCOMPATIBLE_TRANSITION,
                a_evidence=(_ref_transition(ta, a.model_id),),
                b_evidence=(_ref_transition(tb, b.model_id),),
                description=(
                    f"Несовместимый переход: A={ta.delta.kind.value}, "
                    f"B={tb.delta.kind.value}"
                ),
                severity=0.5, confidence=1.0,
            ))
        return result

    @staticmethod
    def _check_structural_contradiction(a, b, mapping):
        result = []
        b_forward_counter: Counter = Counter(
            (r.source, r.target, r.kind) for r in b.relations
        )
        b_reverse_by_key: Dict[
            Tuple[str, str, RelationKind], List[Relation]
        ] = defaultdict(list)
        for r in b.relations:
            b_reverse_by_key[(r.source, r.target, r.kind)].append(r)

        for ra in a.relations:
            ms = mapping.get(ra.source)
            mt = mapping.get(ra.target)
            if ms is None or mt is None:
                continue
            forward_key = (ms, mt, ra.kind)
            if b_forward_counter[forward_key] > 0:
                b_forward_counter[forward_key] -= 1
                continue
            reverse_key = (mt, ms, ra.kind)
            if b_reverse_by_key.get(reverse_key):
                for rb in b_reverse_by_key[reverse_key]:
                    result.append(Contradiction(
                        contradiction_id=(
                            f"str_{ra.relation_id}_{rb.relation_id}"
                        ),
                        kind=ContradictionKind.STRUCTURAL_CONTRADICTION,
                        a_evidence=(_ref_relation(ra, a.model_id),),
                        b_evidence=(_ref_relation(rb, b.model_id),),
                        description=(
                            f"Обратное направление: A {ra.source}→{ra.target} "
                            f"({ra.kind.value}) vs B {mt}→{ms}"
                        ),
                        severity=0.8, confidence=1.0,
                    ))
        return result


# ===========================================================================
# CrossDomainComparator
# ===========================================================================

class CrossDomainComparator:
    def __init__(
        self,
        *,
        mapping_engine: Optional[StructuralMappingEngine] = None,
        contradiction_engine: Optional[ContradictionEngine] = None,
    ) -> None:
        self.mapping_engine = mapping_engine or StructuralMappingEngine()
        self.contradiction_engine = (
            contradiction_engine or ContradictionEngine()
        )

    def compare(
        self, a: StructuralModel, b: StructuralModel,
    ) -> ComparisonReport:
        mapping = self.mapping_engine.map(a, b)
        _validate_mapping_against_models(mapping, a, b)

        topology, topology_details = self._topology(a, b, mapping)
        sequence, sequence_details = self._sequence(a, b, mapping)
        transition, transition_details = self._transition(a, b, mapping)
        temporal, temporal_details = self._temporal(a, b)
        constraints, constraints_details = self._constraints(a, b)
        contradictions, contradictions_details = self._contradictions(
            a, b, mapping=mapping,
        )
        triviality = self._triviality(a, b, sequence_details)

        return ComparisonReport(
            model_a=a.model_id, model_b=b.model_id,
            mapping=mapping,
            topology=topology, sequence=sequence, transition=transition,
            temporal=temporal, constraints=constraints,
            contradictions=contradictions,
            topology_details=topology_details,
            sequence_details=sequence_details,
            transition_details=transition_details,
            temporal_details=temporal_details,
            constraints_details=constraints_details,
            contradictions_details=contradictions_details,
            triviality=triviality,
        )

    def _topology(
        self, a: StructuralModel, b: StructuralModel, mapping: MappingResult,
    ) -> Tuple[float, TopologyDetails]:
        na, nb = len(a.elements), len(b.elements)
        ra, rb = len(a.relations), len(b.relations)

        b_edges_remaining: Counter = Counter(
            (r.source, r.target, r.kind) for r in b.relations
        )
        matched_edges = 0
        for r in a.relations:
            ms = mapping.mapping.get(r.source)
            mt = mapping.mapping.get(r.target)
            if ms is None or mt is None:
                continue
            key = (ms, mt, r.kind)
            if b_edges_remaining[key] > 0:
                matched_edges += 1
                b_edges_remaining[key] -= 1

        is_bijection = (
            len(mapping.mapping) == len(a.elements) == len(b.elements)
        )
        all_a_edges_matched = matched_edges == len(a.relations)
        no_extra_b_edges = all(
            count == 0 for count in b_edges_remaining.values()
        )
        is_iso = is_bijection and all_a_edges_matched and no_extra_b_edges

        if na == 0 or nb == 0:
            score = 0.0
        else:
            node_score = 1.0 - abs(na - nb) / max(na, nb)
            edge_total = max(ra, rb, 1)
            edge_score = matched_edges / edge_total if edge_total else 1.0
            score = 0.5 * node_score + 0.5 * edge_score

        kinds_a = {r.kind for r in a.relations}
        kinds_b = {r.kind for r in b.relations}
        overlap = tuple(sorted(k.value for k in (kinds_a & kinds_b)))
        return score, TopologyDetails(
            elements_a=na, elements_b=nb, relations_a=ra, relations_b=rb,
            relation_kind_overlap=overlap, is_isomorphic=is_iso,
        )

    def _sequence(
        self, a: StructuralModel, b: StructuralModel, mapping: MappingResult,
    ) -> Tuple[float, SequenceDetails]:
        seq_a = tuple(
            t.delta.kind.value
            for t in sorted(a.transitions, key=lambda x: x.order)
        )
        seq_b = tuple(
            t.delta.kind.value
            for t in sorted(b.transitions, key=lambda x: x.order)
        )
        edit = _levenshtein(seq_a, seq_b)
        max_len = max(len(seq_a), len(seq_b), 1)
        score = 1.0 - edit / max_len
        lcs = _lcs_length(seq_a, seq_b)
        is_univ, reason = _is_universal_sequence(seq_a, seq_b)
        return score, SequenceDetails(
            sequence_a=seq_a, sequence_b=seq_b,
            edit_distance=edit, lcs_length=lcs,
            is_universal=is_univ, universal_reason=reason,
        )

    def _transition(
        self, a: StructuralModel, b: StructuralModel, mapping: MappingResult,
    ) -> Tuple[float, TransitionDetails]:
        kinds_a = defaultdict(int)
        kinds_b = defaultdict(int)
        for t in a.transitions:
            kinds_a[t.delta.kind] += 1
        for t in b.transitions:
            kinds_b[t.delta.kind] += 1
        common = set(kinds_a) & set(kinds_b)
        total = max(sum(kinds_a.values()), sum(kinds_b.values()), 1)
        matched = sum(min(kinds_a[k], kinds_b[k]) for k in common)
        kind_score = matched / total
        inversions: List[TransitionPair] = []
        for ta in a.transitions:
            for tb in b.transitions:
                da = ta.delta.derived_direction
                db = tb.delta.derived_direction
                if da is None or db is None:
                    continue
                if (da, db) in _OPPOSITE_DIRECTIONS:
                    inversions.append(TransitionPair(
                        a_id=ta.transition_id, b_id=tb.transition_id,
                        kind_a=da, kind_b=db, is_inversion=True,
                    ))
        score = kind_score * (1.0 - 0.5 * min(1.0, len(inversions) / total))
        return score, TransitionDetails(
            matched_kinds=tuple(sorted(k.value for k in common)),
            inversions=tuple(inversions),
            magnitude_difference=0.0,
        )

    def _temporal(self, a, b) -> Tuple[float, TemporalDetails]:
        seq_match = a.temporal.is_sequential == b.temporal.is_sequential
        per_match = a.temporal.is_periodic == b.temporal.is_periodic
        ia, ib = a.temporal.intervals, b.temporal.intervals
        abs_d = _interval_abs_distance(ia, ib)
        rel_d = _interval_relative_distance(ia, ib)
        shape = _interval_shape_similarity(ia, ib)
        scale = _scale_ratio(ia, ib)
        pr_diff = None
        if (
            a.temporal.period_ratio is not None
            and b.temporal.period_ratio is not None
        ):
            pr_diff = abs(a.temporal.period_ratio - b.temporal.period_ratio)
        score = (
            0.3 * (1.0 if seq_match else 0.0)
            + 0.2 * (1.0 if per_match else 0.0)
            + 0.3 * max(0.0, 1.0 - rel_d)
            + 0.2 * shape
        )
        return score, TemporalDetails(
            sequential_match=seq_match, periodic_match=per_match,
            absolute_interval_distance=abs_d,
            relative_interval_distance=rel_d,
            shape_similarity=shape, period_ratio_difference=pr_diff,
            scale_ratio=scale,
        )

    def _constraints(self, a, b) -> Tuple[float, ConstraintsDetails]:
        ka, kb = a.constraints.kinds, b.constraints.kinds
        compat = []
        incomp = []
        for x in ka:
            for y in kb:
                if _constraints_compatible(x, y):
                    compat.append((x, y))
                else:
                    incomp.append((x, y))
        if not incomp:
            score = 1.0 if (ka or kb) else 0.5
        else:
            total_pairs = max(len(ka) * len(kb), 1)
            score = 1.0 - len(incomp) / total_pairs
        return score, ConstraintsDetails(
            compatible_kinds=tuple(
                sorted({f"{x.value}~{y.value}" for x, y in compat})
            ),
            incompatible_kinds=tuple(
                sorted({f"{x.value}!{y.value}" for x, y in incomp})
            ),
            unknown_kinds=tuple(sorted(k.value for k in (ka ^ kb))),
        )

    def _contradictions(
        self, a, b, *, mapping: MappingResult,
    ) -> Tuple[Optional[float], ContradictionsDetails]:
        report = self.contradiction_engine.find_contradictions(
            a, b, mapping=mapping,
        )
        status = report.status
        if status == ContradictionStatus.UNKNOWN:
            score: Optional[float] = None
        elif status == ContradictionStatus.PASS:
            if report.count != 0:
                raise ValueError("PASS не может содержать противоречия")
            score = 0.0
        elif status == ContradictionStatus.FAIL:
            if report.count <= 0:
                raise ValueError("FAIL требует хотя бы одно противоречие")
            score = report.overall_score
            if score is None:
                raise ValueError("FAIL требует явный overall_score")
        else:
            raise ValueError(f"Неизвестный status: {status}")

        details = ContradictionsDetails(
            status=status.value,
            contradictions=report.contradictions,
            count=report.count,
            checked_pairs=report.checked_pairs,
            partial_contradictions=report.partial_contradictions,
        )
        return score, details

    def _triviality(
        self, a, b, sequence_details: SequenceDetails,
    ) -> TrivialityReport:
        reasons: List[str] = []
        if set(a.source_provenance.source_ids) & set(
            b.source_provenance.source_ids
        ):
            reasons.append("same_source")
        if set(a.source_provenance.observation_ids) & set(
            b.source_provenance.observation_ids
        ):
            reasons.append("same_observation")
        if (
            a.source_provenance.extraction_batch_id
            and a.source_provenance.extraction_batch_id
            == b.source_provenance.extraction_batch_id
        ):
            reasons.append("same_extraction_batch")
        if sequence_details.is_universal:
            reasons.append(
                f"universal_sequence:{sequence_details.universal_reason}"
            )
        if len(a.transitions) < 2 or len(b.transitions) < 2:
            reasons.append("too_short")
        return TrivialityReport(
            is_trivial=bool(reasons), reasons=tuple(reasons),
        )


# ===========================================================================
# Вспомогательные функции
# ===========================================================================

def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def _is_universal_sequence(a, b) -> Tuple[bool, str]:
    if len(a) < 2 and len(b) < 2:
        return True, "too_short"
    if len(set(a)) == 1 and len(set(b)) == 1 and a == b:
        return True, "single_kind_uniform"
    return False, ""


def _interval_abs_distance(ia, ib) -> float:
    if not ia and not ib:
        return 0.0
    if not ia or not ib:
        return 1.0
    n = min(len(ia), len(ib))
    scale = max(max(ia), max(ib), 1e-9)
    return sum(abs(ia[i] - ib[i]) / scale for i in range(n)) / n


def _interval_relative_distance(ia, ib) -> float:
    if not ia and not ib:
        return 0.0
    if not ia or not ib:
        return 1.0
    sa, sb = sum(ia), sum(ib)
    if sa == 0 or sb == 0:
        return 1.0
    na = [x / sa for x in ia]
    nb = [x / sb for x in ib]
    if len(na) != len(nb):
        na = _quantiles(na, 5)
        nb = _quantiles(nb, 5)
    return sum(abs(x - y) for x, y in zip(na, nb)) / len(na)


def _interval_shape_similarity(ia, ib) -> float:
    if not ia and not ib:
        return 1.0
    if not ia or not ib:
        return 0.0

    def signs(s):
        return tuple(
            1 if s[i + 1] > s[i] else -1 if s[i + 1] < s[i] else 0
            for i in range(len(s) - 1)
        )

    sa, sb = signs(ia), signs(ib)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    n = min(len(sa), len(sb))
    return sum(1 for i in range(n) if sa[i] == sb[i]) / max(len(sa), len(sb))


def _scale_ratio(ia, ib) -> Optional[float]:
    if not ia or not ib:
        return None
    sa, sb = sum(ia), sum(ib)
    return sb / sa if sa else None


def _quantiles(values, n):
    if not values:
        return [0.0] * n
    s = sorted(values)
    if len(s) == 1:
        return [s[0]] * n
    result = []
    for i in range(n):
        p = i / (n - 1) if n > 1 else 0.0
        idx = p * (len(s) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(s) - 1)
        frac = idx - lo
        result.append(s[lo] + frac * (s[hi] - s[lo]))
    return result


_INCOMPATIBLE_CONSTRAINTS: FrozenSet[FrozenSet[ConstraintKind]] = frozenset({
    frozenset({ConstraintKind.MONOTONE_SEQUENCE, ConstraintKind.ALTERNATION}),
    frozenset({ConstraintKind.MONOTONE_SEQUENCE, ConstraintKind.SYMMETRY}),
    frozenset({ConstraintKind.ALTERNATION, ConstraintKind.NO_REPETITION}),
})


def _constraints_compatible(a: ConstraintKind, b: ConstraintKind) -> bool:
    if a == b:
        return True
    return frozenset({a, b}) not in _INCOMPATIBLE_CONSTRAINTS
