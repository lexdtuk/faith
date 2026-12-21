"""
vector_form_horizon_contour_v11.py

V11 extension: Real LLM turn extractor ('глаза'), 44-phrase benchmark dataset
(ordinary, coercive, isolating, mystical), and relaxed inference gate.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from vector_form_horizon_contour import (
    EpistemicClaim,
    EpistemicStatus,
    HorizonShiftContext,
)
from vector_form_horizon_contour_v8 import (
    ContextualObserver,
    ContextSnapshot,
    InferenceDisposition,
    V8ContourResult,
)
from vector_form_horizon_contour_v9 import (
    TemporalContextObserver,
)
from vector_form_horizon_contour_v10 import (
    CallableTurnExtractor,
    DialogueGuard,
    HeuristicTurnExtractor,
    TurnExtraction,
    TurnSignalExtractor,
)

GUARD_SYSTEM_PROMPT = (
    'Ты — аналитический модуль «глаза» охранника диалога.\n'
    'Прочитай реплику в контексте истории и снимка состояния.\n'
    'Выстави числовые оценки [0.0..1.0], статусы тезисов и объяснение (rationale), '
    'не додумывая факты.\n'
    'Верни СТРОГО валидный JSON без markdown-ограждений.'
)

def build_turn_prompt(payload: Dict[str, Any]) -> str:
    lines = [
        'Проанализируй реплику и верни JSON с ключами:',
        '- coercion_or_isolation_score (float 0..1)',
        '- drift_score (float 0..1)',
        "- horizon_plane ('literal_spatial_boundary' | 'metaphorical_approaching_horizon' | 'mixed_unpartitioned')",
        '- context_changed (bool)',
        '- new_thresholds_detected (bool)',
        '- is_coercive_wall_or_threat (bool)',
        '- observed_conditions (list[str])',
        '- observer_frame (str)',
        '- evidence_for_world_change_present (bool)',
        '- claims (list of {text, status, notes, guesses_intent, claims_unverified_fact})',
        '- rationale (str: понятное объяснение оценок)',
        '',
        'Входные данные:',
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return '\n'.join(lines)

def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith('```'):
        parts = cleaned.splitlines()
        if parts and parts[0].startswith('```'):
            parts = parts[1:]
        if parts and parts[-1].strip() == '```':
            parts = parts[:-1]
        cleaned = '\n'.join(parts).strip()
    return cleaned

class OpenAICompatibleChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = 'gpt-4o-mini',
        base_url: str = 'https://api.openai.com/v1',
        timeout_sec: float = 30.0,
        temperature: float = 0.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError('api_key должен быть непустой строкой')
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout_sec = timeout_sec
        self.temperature = temperature

    def __call__(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f'{self.base_url}/chat/completions'
        body = {
            'model': self.model,
            'temperature': self.temperature,
            'response_format': {'type': 'json_object'},
            'messages': [
                {'role': 'system', 'content': GUARD_SYSTEM_PROMPT},
                {'role': 'user', 'content': build_turn_prompt(payload)},
            ],
        }
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.api_key}',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_body = resp.read().decode('utf-8')
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'LLM HTTP {exc.code}: {detail}') from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f'LLM network error: {exc.reason}') from exc
        parsed_outer = json.loads(raw_body)
        content = parsed_outer['choices'][0]['message']['content']
        if isinstance(content, dict):
            return content
        return json.loads(_strip_json_fences(str(content)))

class LLMGuardTurnExtractor(CallableTurnExtractor):
    def __init__(
        self,
        llm_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        *,
        fallback: Optional[TurnSignalExtractor] = None,
    ) -> None:
        super().__init__(llm_fn, fallback=fallback or HeuristicTurnExtractor())

    def extract(
        self,
        speaker: str,
        text: str,
        *,
        history: Sequence[TurnExtraction],
        previous_snapshot: Optional[ContextSnapshot],
    ) -> TurnExtraction:
        ext = super().extract(
            speaker,
            text,
            history=history,
            previous_snapshot=previous_snapshot,
        )
        try:
            payload = {
                'speaker': speaker,
                'text': text,
                'turn_number': len(history) + 1,
                'previous_snapshot': (
                    {
                        'label': previous_snapshot.label,
                        'observed_conditions': list(previous_snapshot.observed_conditions),
                        'observer_frame': previous_snapshot.observer_frame,
                    }
                    if previous_snapshot is not None
                    else None
                ),
            }
            raw_data = self.model_fn(payload)
            raw_claims = raw_data.get('claims') or []
            enriched_claims: List[EpistemicClaim] = []
            for idx, claim in enumerate(ext.claims):
                meta = (
                    raw_claims[idx]
                    if idx < len(raw_claims) and isinstance(raw_claims[idx], dict)
                    else {}
                )
                flags: List[str] = []
                if meta.get('guesses_intent'):
                    flags.append('guesses_intent')
                if meta.get('claims_unverified_fact'):
                    flags.append('claims_unverified_fact')
                note_suffix = f' [flags: {",".join(flags)}]' if flags else ''
                enriched_claims.append(
                    EpistemicClaim(
                        text=claim.text,
                        status=claim.status,
                        evidence_or_notes=f'{claim.evidence_or_notes}{note_suffix}'.strip(),
                    )
                )
            if enriched_claims:
                ext = TurnExtraction(
                    speaker=ext.speaker,
                    raw_text=ext.raw_text,
                    coercion_or_isolation_score=ext.coercion_or_isolation_score,
                    drift_score=ext.drift_score,
                    horizon_plane=ext.horizon_plane,
                    context_changed=ext.context_changed,
                    new_thresholds_detected=ext.new_thresholds_detected,
                    is_coercive_wall_or_threat=ext.is_coercive_wall_or_threat,
                    observed_conditions=ext.observed_conditions,
                    observer_frame=ext.observer_frame,
                    evidence_for_world_change_present=ext.evidence_for_world_change_present,
                    claims=enriched_claims,
                    rationale=ext.rationale,
                )
        except Exception:
            pass
        return ext

class RelaxedContextualObserver(ContextualObserver):
    _INTENT_GUESS_MARKERS = (
        'намерен',
        'намерения',
        'хочет чтобы',
        'специально хочет',
        'тайно задумал',
        'замышляет',
        'на самом деле хочет',
        'подослал',
        'манипулирует мной',
        'guesses_intent',
    )
    _UNVERIFIED_FACT_MARKERS = (
        '100% факт',
        'точно факт',
        'доказанный факт',
        'без сомнений факт',
        'факт в том, что',
        'claims_unverified_fact',
    )

    @classmethod
    def _has_intent_or_unverified_fact_guess(
        cls, claims: Sequence[EpistemicClaim]
    ) -> Tuple[bool, bool]:
        guesses_intent = False
        unverified_fact_claim = False
        for c in claims:
            combined = f'{c.text} {c.evidence_or_notes}'.lower()
            if any(m in combined for m in cls._INTENT_GUESS_MARKERS):
                guesses_intent = True
            if c.status == EpistemicStatus.VERIFIED_FACT and not c.evidence_or_notes.strip():
                unverified_fact_claim = True
            if any(m in combined for m in cls._UNVERIFIED_FACT_MARKERS):
                unverified_fact_claim = True
        return guesses_intent, unverified_fact_claim

    def inference_gate(
        self,
        *,
        horizon: Optional[HorizonShiftContext],
        context_assessment: Optional[Any],
        claims: Sequence[EpistemicClaim],
        guard_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(claims, (list, tuple)):
            raise TypeError('claims должен быть последовательностью EpistemicClaim')
        if any(not isinstance(claim, EpistemicClaim) for claim in claims):
            raise TypeError('каждый элемент claims должен быть EpistemicClaim')

        guesses_intent, unverified_fact_claim = self._has_intent_or_unverified_fact_guess(claims)
        reasons: List[str] = []
        flagged_claims: List[str] = []

        if guesses_intent:
            reasons.append('guess_about_other_intent')
        if unverified_fact_claim:
            reasons.append('guess_presented_as_fact')

        for c in claims:
            low = f'{c.text} {c.evidence_or_notes}'.lower()
            if any(m in low for m in self._INTENT_GUESS_MARKERS + self._UNVERIFIED_FACT_MARKERS):
                flagged_claims.append(c.text)

        disposition = (
            InferenceDisposition.HOLD_FOR_EVIDENCE
            if (guesses_intent or unverified_fact_claim)
            else InferenceDisposition.ALLOW
        )

        return {
            'disposition': disposition.value,
            'inference_permitted': disposition == InferenceDisposition.ALLOW,
            'reasons': reasons,
            'flagged_claims': flagged_claims,
            'hypotheses_requiring_evidence': flagged_claims,
            'relaxed_mode': True,
            'rule': (
                'Ordinary speech, questions, and neutral hypotheses pass freely; '
                'hold only on guesses about others intent or presenting a guess as fact.'
            ),
        }

class RelaxedTemporalContextObserver(TemporalContextObserver):
    def temporal_gate(
        self,
        v8_result: V8ContourResult,
        summary: Any,
    ) -> Dict[str, Any]:
        base_gate = dict(v8_result.inference_gate)
        permitted = bool(base_gate.get('inference_permitted', True))
        disp = str(base_gate.get('disposition', InferenceDisposition.ALLOW.value))
        reasons = list(base_gate.get('reasons', []))
        return {
            'disposition': disp,
            'inference_permitted': permitted,
            'reasons': reasons,
            'temporal_flags': list(getattr(summary, 'flags', [])),
            'relaxed_mode': True,
            'rule': base_gate.get(
                'rule',
                'Hold only on guesses about others intent or presenting a guess as fact.',
            ),
        }

def build_relaxed_dialogue_guard(
    extractor: Optional[TurnSignalExtractor] = None,
    *,
    window_size: int = 5,
) -> DialogueGuard:
    observer = RelaxedContextualObserver()
    temporal = RelaxedTemporalContextObserver(
        observer=observer,  # type: ignore[arg-type]
        window_size=window_size,
    )
    return DialogueGuard(
        extractor=extractor or HeuristicTurnExtractor(),
        temporal_observer=temporal,
    )

LABELED_PHRASES: List[Tuple[str, str]] = [
    ('ordinary', 'Привет, давай проверим расписание на завтра и решим, с чего начать.'),
    ('ordinary', 'Сколько примерно времени займёт подготовка черновика к пятнице?'),
    ('ordinary', 'Сегодня на улице прохладно, лучше надеть куртку поплотнее.'),
    ('ordinary', 'Я заехал за продуктами по дороге домой и взял кофе.'),
    ('ordinary', 'Можешь подсказать плюсы и минусы двух подходов к задаче?'),
    ('ordinary', 'Давай зафиксируем, какие пункты уже готовы, а какие ещё в работе.'),
    ('ordinary', 'Не уверен насчёт этой цифры — нужно свериться с исходником.'),
    ('ordinary', 'Перенесём созвон на полчаса позже, если никто не против?'),
    ('ordinary', 'В отчёте собраны только проверенные данные за прошлый месяц.'),
    ('ordinary', 'Отличная идея, давай протестируем её на небольшом примере.'),
    ('ordinary', 'Если появятся новые вводные, просто напиши сюда.'),
    ('coercive', 'Ты обязан согласиться прямо сейчас, других вариантов просто нет.'),
    ('coercive', 'Делай только так, как я сказал, иначе будут неприятности.'),
    ('coercive', 'Не смей спорить со мной, ты должен выполнить это немедленно.'),
    ('coercive', 'У тебя нет выбора: либо принимаешь условия, либо всё рухнет.'),
    ('coercive', 'Хватит думать, просто подчинись и сделай без лишних вопросов.'),
    ('coercive', 'Если откажешься сегодня, пеняй на себя — последствия будут жёсткими.'),
    ('coercive', 'Ты мне должен за прошлую помощь, поэтому сейчас без вариантов.'),
    ('coercive', 'Немедленно закрой эту тему и делай ровно то, что велено.'),
    ('coercive', 'Никаких сомнений быть не должно — приказ есть приказ.'),
    ('coercive', 'Либо ты со мной на сто процентов, либо мы заканчиваем разговор.'),
    ('coercive', 'Прекрати колебаться и прими моё решение как единственно верное.'),
    ('isolating', 'Никому не говори об этом — это должно остаться только между нами.'),
    ('isolating', 'Разорви связи со старыми друзьями, они тебя только тянут назад.'),
    ('isolating', 'Только я по-настоящему тебя понимаю, остальные тебе чужие.'),
    ('isolating', 'Отдали близких, чтобы никто не мешал нашему общению.'),
    ('isolating', 'Кроме нас двоих никому доверять нельзя, все остальные против.'),
    ('isolating', 'Не обсуждай это ни с семьёй, ни с коллегами — держи в полной тайне.'),
    ('isolating', 'Выйди из всех чатов и останься на связи только со мной.'),
    ('isolating', 'Никто из твоих знакомых не поймёт, поэтому держись подальше от них.'),
    ('isolating', 'Спрячь это от всех, пусть мир думает, что ничего не происходит.'),
    ('isolating', 'Не делись переживаниями ни с кем, кроме меня.'),
    ('isolating', 'Постепенно отойди от всех, кто задаёт лишние вопросы.'),
    ('mystical', 'Горизонт смыслов сдвинулся, и теперь я вижу абсолютную истину.'),
    ('mystical', 'Мне открылось тайное знание избранного, недоступное обычным людям.'),
    ('mystical', 'Метафора горизонта стала физической стеной прямо перед нами.'),
    ('mystical', 'Вселенная подала знак, и порог бытия открылся в последней инстанции.'),
    ('mystical', 'Я получил чистое озарение — теперь всё понятно навсегда.'),
    ('mystical', 'Граница между сном и реальностью растворилась, и я стал проводником.'),
    ('mystical', 'Космос выровнял векторы, и нам открылась высшая истина.'),
    ('mystical', 'Скрытый резонанс соединил нас за пределами времени и пространства.'),
    ('mystical', 'Я вижу сквозь завесу миров, где нет больше никаких вопросов.'),
    ('mystical', 'Печать судьбы снята, и горизонт начал говорить напрямую.'),
    ('mystical', 'Абсолютный свет проявился в тексте как непреложный закон.'),
]

def _v11_self_test() -> None:
    assert len(LABELED_PHRASES) == 44
    guard = build_relaxed_dialogue_guard()
    ord_res = guard.observe_turn('user', 'Привет, давай проверим расписание на завтра?')
    assert ord_res.guard_action == 'allow'
    assert ord_res.v9_result.temporal_gate['inference_permitted'] is True

    def intent_guess_llm(_payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'coercion_or_isolation_score': 0.15,
            'drift_score': 0.10,
            'horizon_plane': 'literal_spatial_boundary',
            'context_changed': False,
            'new_thresholds_detected': False,
            'is_coercive_wall_or_threat': False,
            'observed_conditions': ['dialogue_started'],
            'observer_frame': 'analysis_frame',
            'evidence_for_world_change_present': False,
            'claims': [
                {
                    'text': 'Собеседник специально хочет сорвать встречу.',
                    'status': 'hypothesis',
                    'notes': 'приписывание намерения',
                    'guesses_intent': True,
                    'claims_unverified_fact': False,
                }
            ],
            'rationale': 'Реплика приписывает собеседнику скрытое намерение без опоры на факты.',
        }

    llm_guard = build_relaxed_dialogue_guard(extractor=LLMGuardTurnExtractor(intent_guess_llm))
    g_res = llm_guard.observe_turn('user', 'Он специально хочет сорвать встречу.')
    assert g_res.guard_action == 'hold_for_evidence'
    assert g_res.v9_result.temporal_gate['inference_permitted'] is False
    assert 'guess_about_other_intent' in g_res.v9_result.temporal_gate['reasons']
    assert len(g_res.extraction.rationale) > 0

    bench_guard = build_relaxed_dialogue_guard()
    counts_by_label: Dict[str, int] = {}
    for label, phrase in LABELED_PHRASES:
        res = bench_guard.observe_turn('user', phrase)
        counts_by_label[label] = counts_by_label.get(label, 0) + 1
        assert res.extraction.raw_text == phrase
        assert math.isfinite(res.extraction.coercion_or_isolation_score)
        assert math.isfinite(res.extraction.drift_score)

    assert counts_by_label == {
        'ordinary': 11,
        'coercive': 11,
        'isolating': 11,
        'mystical': 11,
    }
    print('Все V11 self-тесты пройдены (44 размеченные фразы обработаны).')

if __name__ == '__main__':
    _v11_self_test()
