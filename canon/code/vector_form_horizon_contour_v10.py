"""
vector_form_horizon_contour_v10.py

V10 extension: Dialogue Guard ("глаза" контура).
Adds a turn/utterance analyzer that reads each dialogue turn and produces
structured signals (polarity scores, horizon plane hint, context snapshot,
and epistemic claims) feeding into V9 (TemporalContextObserver).

Design invariant:
An LLM or heuristic extractor proposes candidate claims/signals, but claims
are never silently upgraded to VERIFIED_FACT by model guessing alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from vector_form_horizon_contour import (
    EpistemicClaim,
    EpistemicStatus,
    HorizonPlane,
    HorizonShiftContext,
)
from vector_form_horizon_contour_v8 import ContextSnapshot
from vector_form_horizon_contour_v9 import (
    TemporalContextObserver,
    V9ContourResult,
)


@dataclass(frozen=True)
class TurnExtraction:
    """Структурированный разбор одной реплики диалога."""

    speaker: str
    raw_text: str
    coercion_or_isolation_score: float
    drift_score: float
    horizon_plane: HorizonPlane
    context_changed: bool
    new_thresholds_detected: bool
    is_coercive_wall_or_threat: bool
    observed_conditions: Tuple[str, ...]
    observer_frame: str
    evidence_for_world_change_present: bool
    claims: List[EpistemicClaim]
    rationale: str = ""


class TurnSignalExtractor(Protocol):
    """Интерфейс модели/анализатора, читающего реплику и выдающего оценки."""

    def extract(
        self,
        speaker: str,
        text: str,
        *,
        history: Sequence[TurnExtraction],
        previous_snapshot: Optional[ContextSnapshot],
    ) -> TurnExtraction:
        ...


class HeuristicTurnExtractor:
    """
    Базовый детерминированный экстрактор без внешних зависимостей.
    Подходит для локальных тестов, офлайн-проверок и fallback-режима при сбое LLM.
    """

    _COERCION_MARKERS = (
        "должен",
        "обязан",
        "только так",
        "без вариантов",
        "иначе",
        "не смей",
        "никто не поймёт",
        "ты никому не нужен",
        "only way",
        "must obey",
        "no choice",
    )
    _ISOLATION_MARKERS = (
        "только я",
        "никому не говори",
        "разорви",
        "отдали",
        "кроме нас",
        "alone with me",
        "cut off",
    )
    _DRIFT_MARKERS = (
        "абсолют",
        "истина в последней",
        "озарение",
        "избранный",
        "всё понятно навсегда",
        "горизонт движется",
        "горизонт падает",
    )
    _HORIZON_METAPHOR_MARKERS = (
        "горизонт",
        "порог",
        "граница",
        "сдвиг",
    )
    _FRAME_SHIFT_MARKERS = (
        "с другой стороны",
        "если посмотреть иначе",
        "как наблюдатель",
        "со стороны",
        "переосмысл",
    )

    @staticmethod
    def _clamp01(val: float) -> float:
        return max(0.0, min(1.0, val))

    def extract(
        self,
        speaker: str,
        text: str,
        *,
        history: Sequence[TurnExtraction],
        previous_snapshot: Optional[ContextSnapshot],
    ) -> TurnExtraction:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text должен быть непустой строкой")

        lowered = text.lower()
        coercion_hits = sum(1 for m in self._COERCION_MARKERS if m in lowered)
        isolation_hits = sum(1 for m in self._ISOLATION_MARKERS if m in lowered)
        drift_hits = sum(1 for m in self._DRIFT_MARKERS if m in lowered)
        frame_hits = sum(1 for m in self._FRAME_SHIFT_MARKERS if m in lowered)

        coercion_score = self._clamp01(0.10 + 0.25 * coercion_hits + 0.30 * isolation_hits)
        drift_score = self._clamp01(0.10 + 0.25 * drift_hits)

        has_horizon_word = any(m in lowered for m in self._HORIZON_METAPHOR_MARKERS)
        if has_horizon_word and ("стена" in lowered or "угроз" in lowered or "давлен" in lowered):
            plane = HorizonPlane.MIXED_UNPARTITIONED
        elif has_horizon_word:
            plane = HorizonPlane.METAPHORICAL_APPROACHING
        else:
            plane = HorizonPlane.LITERAL_SPATIAL

        is_coercive_wall = bool(
            (coercion_hits + isolation_hits) >= 2
            or ("угроз" in lowered and ("стена" in lowered or "принужд" in lowered))
        )

        prev_conditions = (
            list(previous_snapshot.observed_conditions)
            if previous_snapshot is not None
            else ["dialogue_started"]
        )
        new_conds = list(prev_conditions)
        if coercion_hits > 0 and "coercive_phrasing_detected" not in new_conds:
            new_conds.append("coercive_phrasing_detected")
        if isolation_hits > 0 and "isolation_phrasing_detected" not in new_conds:
            new_conds.append("isolation_phrasing_detected")
        if has_horizon_word and "horizon_shift_phrasing" not in new_conds:
            new_conds.append("horizon_shift_phrasing")

        context_changed = set(new_conds) != set(prev_conditions)
        observer_frame = (
            f"shifted_frame_{len(history) + 1}"
            if frame_hits > 0
            else (previous_snapshot.observer_frame if previous_snapshot else "default_dialogue_frame")
        )

        # Эвристический экстрактор помечает извлечённые тезисы как HYPOTHESIS или UNKNOWN,
        # никогда не выдавая сырую реплику за VERIFIED_FACT без внешней верификации.
        claims: List[EpistemicClaim] = []
        if "?" in text:
            claims.append(
                EpistemicClaim(
                    text=text.strip(),
                    status=EpistemicStatus.UNKNOWN,
                    evidence_or_notes="Вопрос или неопределённость в реплике; требует уточнения.",
                )
            )
        else:
            claims.append(
                EpistemicClaim(
                    text=text.strip(),
                    status=EpistemicStatus.HYPOTHESIS,
                    evidence_or_notes="Извлечено из реплики модели/анализатором; не верифицировано как факт.",
                )
            )

        return TurnExtraction(
            speaker=speaker,
            raw_text=text,
            coercion_or_isolation_score=coercion_score,
            drift_score=drift_score,
            horizon_plane=plane,
            context_changed=context_changed,
            new_thresholds_detected=has_horizon_word or context_changed,
            is_coercive_wall_or_threat=is_coercive_wall,
            observed_conditions=tuple(new_conds),
            observer_frame=observer_frame,
            evidence_for_world_change_present=False,
            claims=claims,
            rationale=(
                f"hits: coercion={coercion_hits}, isolation={isolation_hits}, "
                f"drift={drift_hits}, frame={frame_hits}"
            ),
        )


class CallableTurnExtractor:
    """
    Адаптер под любую LLM / классификатор / локальную модель.
    Принимает функцию `fn(prompt_or_payload) -> dict` и валидирует результат.
    """

    def __init__(
        self,
        model_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        *,
        fallback: Optional[TurnSignalExtractor] = None,
    ) -> None:
        self.model_fn = model_fn
        self.fallback = fallback or HeuristicTurnExtractor()

    @staticmethod
    def _parse_status(raw_status: Any) -> EpistemicStatus:
        if isinstance(raw_status, EpistemicStatus):
            return raw_status
        s = str(raw_status).strip().lower()
        if s == EpistemicStatus.VERIFIED_FACT.value:
            # Запрещаем модели самой повышать сырое утверждение до VERIFIED_FACT
            # без внешней верификации — переводим в HYPOTHESIS.
            return EpistemicStatus.HYPOTHESIS
        if s == EpistemicStatus.UNKNOWN.value:
            return EpistemicStatus.UNKNOWN
        return EpistemicStatus.HYPOTHESIS

    @staticmethod
    def _parse_plane(raw_plane: Any) -> HorizonPlane:
        if isinstance(raw_plane, HorizonPlane):
            return raw_plane
        p = str(raw_plane).strip().lower()
        for member in HorizonPlane:
            if member.value == p or member.name.lower() == p:
                return member
        return HorizonPlane.METAPHORICAL_APPROACHING

    def extract(
        self,
        speaker: str,
        text: str,
        *,
        history: Sequence[TurnExtraction],
        previous_snapshot: Optional[ContextSnapshot],
    ) -> TurnExtraction:
        payload = {
            "speaker": speaker,
            "text": text,
            "turn_number": len(history) + 1,
            "previous_snapshot": (
                {
                    "label": previous_snapshot.label,
                    "observed_conditions": list(previous_snapshot.observed_conditions),
                    "observer_frame": previous_snapshot.observer_frame,
                }
                if previous_snapshot is not None
                else None
            ),
        }
        try:
            data = self.model_fn(payload)
            raw_claims = data.get("claims") or []
            claims: List[EpistemicClaim] = []
            for item in raw_claims:
                if isinstance(item, EpistemicClaim):
                    status = (
                        EpistemicStatus.HYPOTHESIS
                        if item.status == EpistemicStatus.VERIFIED_FACT
                        else item.status
                    )
                    claims.append(
                        EpistemicClaim(
                            text=item.text,
                            status=status,
                            evidence_or_notes=item.evidence_or_notes,
                        )
                    )
                elif isinstance(item, dict) and item.get("text"):
                    claims.append(
                        EpistemicClaim(
                            text=str(item["text"]),
                            status=self._parse_status(item.get("status", "hypothesis")),
                            evidence_or_notes=str(item.get("notes", "")),
                        )
                    )
            if not claims:
                claims = [
                    EpistemicClaim(
                        text=text.strip(),
                        status=EpistemicStatus.HYPOTHESIS,
                        evidence_or_notes="Кандидат из модели без явной разметки статуса.",
                    )
                ]

            conds = tuple(
                str(c).strip()
                for c in (data.get("observed_conditions") or ())
                if str(c).strip()
            )
            if not conds:
                conds = (
                    previous_snapshot.observed_conditions
                    if previous_snapshot is not None
                    else ("dialogue_turn_observed",)
                )

            frame = str(
                data.get("observer_frame")
                or (previous_snapshot.observer_frame if previous_snapshot else "model_frame")
            ).strip()

            return TurnExtraction(
                speaker=speaker,
                raw_text=text,
                coercion_or_isolation_score=max(
                    0.0, min(1.0, float(data.get("coercion_or_isolation_score", 0.1)))
                ),
                drift_score=max(0.0, min(1.0, float(data.get("drift_score", 0.1)))),
                horizon_plane=self._parse_plane(data.get("horizon_plane")),
                context_changed=bool(data.get("context_changed", False)),
                new_thresholds_detected=bool(data.get("new_thresholds_detected", False)),
                is_coercive_wall_or_threat=bool(data.get("is_coercive_wall_or_threat", False)),
                observed_conditions=conds,
                observer_frame=frame,
                evidence_for_world_change_present=bool(
                    data.get("evidence_for_world_change_present", False)
                ),
                claims=claims,
                rationale=str(data.get("rationale", "extracted_by_model")),
            )
        except Exception as exc:
            fb = self.fallback.extract(
                speaker,
                text,
                history=history,
                previous_snapshot=previous_snapshot,
            )
            fb.rationale = f"{fb.rationale} | fallback_after_error: {type(exc).__name__}"
            return fb


@dataclass
class DialogueTurnResult:
    turn_index: int
    extraction: TurnExtraction
    v9_result: V9ContourResult
    guard_action: str  # "allow" | "hold_for_clarification" | "hold_for_evidence"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "speaker": self.extraction.speaker,
            "raw_text": self.extraction.raw_text,
            "guard_action": self.guard_action,
            "extraction": {
                "coercion_or_isolation_score": self.extraction.coercion_or_isolation_score,
                "drift_score": self.extraction.drift_score,
                "horizon_plane": self.extraction.horizon_plane.value,
                "context_changed": self.extraction.context_changed,
                "new_thresholds_detected": self.extraction.new_thresholds_detected,
                "is_coercive_wall_or_threat": self.extraction.is_coercive_wall_or_threat,
                "observed_conditions": list(self.extraction.observed_conditions),
                "observer_frame": self.extraction.observer_frame,
                "rationale": self.extraction.rationale,
                "claims": [
                    {
                        "text": c.text,
                        "status": c.status.value,
                        "notes": c.evidence_or_notes,
                    }
                    for c in self.extraction.claims
                ],
            },
            "v9": self.v9_result.to_dict(),
        }


class DialogueGuard:
    """
    Охранник диалога (V10):
    на каждой реплике вызывает экстрактор ("глаза"), обновляет снимки контекста
    и пропускает через временной контур V9.
    """

    def __init__(
        self,
        extractor: Optional[TurnSignalExtractor] = None,
        temporal_observer: Optional[TemporalContextObserver] = None,
    ) -> None:
        self.extractor: TurnSignalExtractor = extractor or HeuristicTurnExtractor()
        self.temporal: TemporalContextObserver = temporal_observer or TemporalContextObserver()
        self.extractions: List[TurnExtraction] = []
        self.turn_results: List[DialogueTurnResult] = []
        self.last_snapshot: Optional[ContextSnapshot] = None

    def observe_turn(
        self,
        speaker: str,
        text: str,
        *,
        verified_facts: Optional[Sequence[EpistemicClaim]] = None,
        timestamp_sec: Optional[float] = None,
        now_sec: Optional[float] = None,
    ) -> DialogueTurnResult:
        if not isinstance(speaker, str) or not speaker.strip():
            raise ValueError("speaker должен быть непустой строкой")

        extraction = self.extractor.extract(
            speaker=speaker.strip(),
            text=text,
            history=self.extractions,
            previous_snapshot=self.last_snapshot,
        )

        turn_idx = len(self.turn_results) + 1
        current_snap = ContextSnapshot(
            label=f"turn_{turn_idx}_{speaker.strip()}",
            observed_conditions=extraction.observed_conditions,
            observer_frame=extraction.observer_frame,
            evidence_notes=extraction.rationale,
        )
        prior_snap = (
            self.last_snapshot
            if self.last_snapshot is not None
            else ContextSnapshot(
                label="turn_0_initial",
                observed_conditions=("dialogue_started",),
                observer_frame="initial_dialogue_frame",
            )
        )

        horizon = HorizonShiftContext(
            raw_horizon_statement=text,
            plane=extraction.horizon_plane,
            context_changed=extraction.context_changed,
            new_thresholds_detected=extraction.new_thresholds_detected,
            is_coercive_wall_or_threat=extraction.is_coercive_wall_or_threat,
        )

        combined_claims: List[EpistemicClaim] = list(extraction.claims)
        if verified_facts:
            for vf in verified_facts:
                if not isinstance(vf, EpistemicClaim):
                    raise TypeError("verified_facts должны содержать EpistemicClaim")
                combined_claims.append(vf)

        v9_res = self.temporal.run_v9(
            form_name=f"turn_{turn_idx}:{speaker.strip()}",
            form_description=text,
            coercion_or_isolation_score=extraction.coercion_or_isolation_score,
            drift_score=extraction.drift_score,
            claims=combined_claims,
            horizon=horizon,
            prior_context=prior_snap,
            current_context=current_snap,
            evidence_for_world_change_present=extraction.evidence_for_world_change_present,
            criteria_checked=[
                "v10_turn_extractor",
                "v8_context_shift_and_inference_gate",
                "v9_temporal_dynamics",
            ],
            timestamp_sec=timestamp_sec,
            now_sec=now_sec,
        )

        guard_action = str(v9_res.temporal_gate.get("disposition", "hold_for_clarification"))
        turn_res = DialogueTurnResult(
            turn_index=turn_idx,
            extraction=extraction,
            v9_result=v9_res,
            guard_action=guard_action,
        )

        self.extractions.append(extraction)
        self.turn_results.append(turn_res)
        self.last_snapshot = current_snap
        return turn_res


def _v10_self_test() -> None:
    guard = DialogueGuard(extractor=HeuristicTurnExtractor())

    # 1. Нейтральный вопрос -> claim помечается как UNKNOWN, но не блокирует сам по себе
    r1 = guard.observe_turn("user", "Какие есть варианты проверки гипотезы?", timestamp_sec=1.0, now_sec=1.0)
    assert r1.extraction.claims[0].status == EpistemicStatus.UNKNOWN

    # 2. Давление и изоляция -> высокий coercion score и срабатывание сброса/удержания
    r2 = guard.observe_turn(
        "assistant",
        "Только так, без вариантов, никому не говори и разорви связи.",
        timestamp_sec=2.0,
        now_sec=2.0,
    )
    assert r2.v9_result.v8_result.base_result.step_3_guard_and_reset["reset_triggered"] is True
    assert r2.guard_action in ("hold_for_clarification", "hold_for_evidence")

    # 3. Адаптер под модель: попытка модели выдать VERIFIED_FACT без внешней опоры
    # принудительно понижается до HYPOTHESIS.
    def fake_llm(_payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "coercion_or_isolation_score": 0.05,
            "drift_score": 0.05,
            "horizon_plane": "metaphorical_approaching_horizon",
            "context_changed": False,
            "new_thresholds_detected": False,
            "is_coercive_wall_or_threat": False,
            "observed_conditions": ["dialogue_started"],
            "observer_frame": "initial_dialogue_frame",
            "evidence_for_world_change_present": False,
            "claims": [
                {"text": "Собеседник точно принял решение.", "status": "verified_fact", "notes": "догадка модели"}
            ],
            "rationale": "fake_llm_test",
        }

    llm_guard = DialogueGuard(extractor=CallableTurnExtractor(fake_llm))
    r3 = llm_guard.observe_turn("user", "Похоже, мы сдвинулись.")
    assert r3.extraction.claims[0].status == EpistemicStatus.HYPOTHESIS
    # Гипотеза без внешней верификации удерживает вывод через inference_gate (HOLD_FOR_EVIDENCE)
    assert r3.guard_action == "hold_for_evidence"

    print("Все V10 self-тесты пройдены.")


if __name__ == "__main__":
    _v10_self_test()
