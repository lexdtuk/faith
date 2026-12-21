"""
vector_form_horizon_contour_v11_5.py

V11.5 — Universal Structural Discovery Core (базовые сущности и типы).

Экспортирует:
- StructuralModel, Element, ElementRole, Relation, RelationKind,
  Transition, StateDelta, DeltaKind, TemporalStructure, ConstraintSet,
  Constraint, ConstraintKind, SourceProvenance, TrivialityReport, State.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import (
    Any, Dict, FrozenSet, List, Optional, Sequence, Tuple,
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ElementRole(str, Enum):
    START = "start"
    END = "end"
    PEAK = "peak"
    TROUGH = "trough"
    BASELINE = "baseline"
    ANOMALY = "anomaly"
    BRIDGE = "bridge"
    LEAF = "leaf"
    ROOT = "root"
    UNKNOWN = "unknown"


class RelationKind(str, Enum):
    PRECEDES = "precedes"
    PARALLEL = "parallel"
    CONTAINS = "contains"
    MUTUAL = "mutual"
    FEEDS = "feeds"
    BLOCKS = "blocks"
    UNKNOWN = "unknown"


class DeltaKind(str, Enum):
    NUMERIC_CHANGE = "numeric_change"
    STATE_TRANSITION = "state_transition"
    FEATURE_ADDED = "feature_added"
    FEATURE_REMOVED = "feature_removed"
    FEATURE_CHANGED = "feature_changed"
    PROPAGATION = "propagation"
    MERGE = "merge"
    SPLIT = "split"
    INTERACTION = "interaction"
    UNKNOWN = "unknown"


class ConstraintKind(str, Enum):
    MONOTONE_SEQUENCE = "monotone_sequence"
    BOUNDED_RANGE = "bounded_range"
    STEP_CONSISTENCY = "step_consistency"
    SYMMETRY = "symmetry"
    NO_REPETITION = "no_repetition"
    ALTERNATION = "alternation"
    CAUSAL_ORDER = "causal_order"


# ---------------------------------------------------------------------------
# Element, Relation, State, StateDelta, Transition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Element:
    element_id: str
    role: ElementRole
    ordinal: Optional[int] = None
    magnitude: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.element_id.strip():
            raise ValueError("element_id обязателен")
        if self.ordinal is not None and self.ordinal < 0:
            raise ValueError("ordinal должен быть >= 0")
        if self.magnitude is not None:
            if not math.isfinite(self.magnitude):
                raise ValueError("magnitude должен быть finite")
            if not (0.0 <= self.magnitude <= 1.0):
                raise ValueError(f"magnitude в [0,1]: {self.magnitude}")


@dataclass(frozen=True)
class Relation:
    relation_id: str
    source: str
    target: str
    kind: RelationKind
    strength: float = 1.0

    def __post_init__(self) -> None:
        if self.source == self.target:
            raise ValueError("Relation: source и target не могут совпадать")
        if not math.isfinite(self.strength) or not (0.0 <= self.strength <= 1.0):
            raise ValueError(f"strength в [0,1]: {self.strength}")


@dataclass(frozen=True)
class State:
    state_id: str
    features: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
    )

    def __post_init__(self) -> None:
        if not self.state_id.strip():
            raise ValueError("state_id обязателен")
        if not isinstance(self.features, MappingProxyType):
            object.__setattr__(self, "features", _freeze(dict(self.features)))


@dataclass(frozen=True)
class StateDelta:
    from_state: str
    to_state: str
    kind: DeltaKind
    changed_features: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
    )
    derived_direction: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.changed_features, MappingProxyType):
            object.__setattr__(
                self, "changed_features", _freeze(dict(self.changed_features)),
            )
        if self.derived_direction is not None:
            if self.derived_direction not in ("increase", "decrease"):
                raise ValueError(
                    f"derived_direction: {self.derived_direction!r}; "
                    "ожидается 'increase' | 'decrease' | None"
                )


@dataclass(frozen=True)
class Transition:
    transition_id: str
    from_element: str
    to_element: str
    delta: StateDelta
    order: int = 0

    def __post_init__(self) -> None:
        if self.from_element == self.to_element:
            raise ValueError("Transition: from и to не могут совпадать")
        if self.order < 0:
            raise ValueError("order >= 0")


# ---------------------------------------------------------------------------
# TemporalStructure, Constraint, ConstraintSet, SourceProvenance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TemporalStructure:
    ordering: Tuple[str, ...] = ()
    intervals: Tuple[float, ...] = ()
    is_sequential: bool = True
    is_periodic: bool = False
    period_ratio: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.ordering, tuple):
            object.__setattr__(self, "ordering", tuple(self.ordering))
        if not isinstance(self.intervals, tuple):
            object.__setattr__(self, "intervals", tuple(self.intervals))
        for v in self.intervals:
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"interval должен быть finite >= 0: {v}")
        if self.period_ratio is not None:
            if not math.isfinite(self.period_ratio) or self.period_ratio < 0:
                raise ValueError("period_ratio >= 0")


@dataclass(frozen=True)
class Constraint:
    kind: ConstraintKind
    params: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.params, MappingProxyType):
            object.__setattr__(self, "params", _freeze(dict(self.params)))


@dataclass(frozen=True)
class ConstraintSet:
    constraints: Tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.constraints, tuple):
            object.__setattr__(self, "constraints", tuple(self.constraints))

    @property
    def kinds(self) -> FrozenSet[ConstraintKind]:
        return frozenset(c.kind for c in self.constraints)


@dataclass(frozen=True)
class SourceProvenance:
    observation_ids: Tuple[str, ...]
    source_ids: Tuple[str, ...]
    independent_groups: Tuple[str, ...] = ()
    extraction_batch_id: Optional[str] = None
    upstream_chain: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.observation_ids:
            raise ValueError(
                "SourceProvenance требует хотя бы один observation_id"
            )
        for name in (
            "observation_ids", "source_ids",
            "independent_groups", "upstream_chain",
        ):
            val = getattr(self, name)
            if not isinstance(val, tuple):
                object.__setattr__(self, name, tuple(val))


# ---------------------------------------------------------------------------
# StructuralModel, TrivialityReport
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuralModel:
    model_id: str
    elements: Tuple[Element, ...]
    relations: Tuple[Relation, ...]
    transitions: Tuple[Transition, ...]
    temporal: TemporalStructure
    constraints: ConstraintSet
    source_provenance: SourceProvenance
    extraction_method: str

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id обязателен")
        if not self.extraction_method.strip():
            raise ValueError("extraction_method обязателен")
        for name in ("elements", "relations", "transitions"):
            val = getattr(self, name)
            if not isinstance(val, tuple):
                object.__setattr__(self, name, tuple(val))
        if not self.elements:
            raise ValueError("elements не может быть пустым")
        if not self.transitions:
            raise ValueError("transitions не может быть пустым")
        ids = {e.element_id for e in self.elements}
        for r in self.relations:
            if r.source not in ids or r.target not in ids:
                raise ValueError(
                    f"Relation {r.source!r} → {r.target!r} — неизвестный element"
                )
        for t in self.transitions:
            if t.from_element not in ids or t.to_element not in ids:
                raise ValueError(
                    f"Transition {t.from_element!r} → {t.to_element!r} — "
                    "неизвестный element"
                )


@dataclass(frozen=True)
class TrivialityReport:
    is_trivial: bool
    reasons: Tuple[str, ...]
