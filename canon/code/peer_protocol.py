import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Mapping, MutableSet, Optional, Union

__all__ = [
    "ByteBuffer",
    "KeyInput",
    "ProtocolError",
    "ProtocolValidationError",
    "ProtocolIntegrityError",
    "ProtocolExpiredError",
    "ProtocolReplayError",
    "encode_utf8_stream",
    "decode_utf8_bytes",
    "decode_utf8_stream",
    "encode_with_tag",
    "decode_with_tag",
    "to_printable",
    "from_printable",
    "ExpiringNonceCache",
    "PeerProtocolFrame",
]

ByteBuffer = Union[bytes, bytearray, memoryview]
KeyInput = Optional[Union[str, ByteBuffer]]

_DEFAULT_KEY: bytes = b"\x5a\x13\x07\x1f\x0b\x29\x0d\x17"
_FALLBACK_NON_EMPTY_KEY: bytes = b"\x01"
_SUPPORTED_VERSIONS = (1,)

logger = logging.getLogger(__name__)


# ============================================================================
# 1. Исключения и валидация буферов / потоков
# ============================================================================


class ProtocolError(Exception):
    """Базовое исключение протокола обмена."""


class ProtocolValidationError(ProtocolError, ValueError):
    """Ошибка валидации входных данных, типов или инвариантов кадра."""


class ProtocolIntegrityError(ProtocolError, ValueError):
    """Ошибка проверки целостности или подписи HMAC-SHA256."""


class ProtocolExpiredError(ProtocolError, ValueError):
    """Ошибка просроченного кадра или недопустимого сдвига времени."""


class ProtocolReplayError(ProtocolError, ValueError):
    """Ошибка повторного воспроизведения пакета с уже использованным nonce."""


def _validate_byte_buffer(buf: Any, name: str, allow_empty: bool = True) -> None:
    """Проверяет, что buf является плоским байтовым буфером (bytes, bytearray, memoryview)."""
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} должен быть bytes, bytearray или memoryview")
    if isinstance(buf, memoryview):
        if buf.format != "B":
            raise TypeError(f"memoryview {name} должен иметь формат 'B' (байты)")
        if buf.ndim != 1:
            raise ProtocolValidationError(
                f"memoryview {name} должен быть одномерным (ndim == 1)"
            )
    if not allow_empty and len(buf) == 0:
        raise ProtocolValidationError(f"{name} не должен быть пустым")


def _validate_byte_stream(stream: Any) -> List[int]:
    """Проверяет, что stream — список целых чисел int в диапазоне 0..255."""
    if not isinstance(stream, list):
        raise TypeError("stream должен быть списком int")
    for i, x in enumerate(stream):
        if type(x) is not int or not (0 <= x <= 255):
            raise TypeError(f"Элемент [{i}] должен быть целым числом в диапазоне 0..255")
    return stream


def _derive_key_bytes(key: KeyInput) -> bytes:
    """Превращает входной ключ в непустую последовательность байтов."""
    if key is None:
        return _DEFAULT_KEY
    if not isinstance(key, str):
        _validate_byte_buffer(key, "key", allow_empty=True)
        raw = bytes(key)
    else:
        raw = key.encode("utf-8")
    return raw if raw else _FALLBACK_NON_EMPTY_KEY


def _resolve_key(key: KeyInput, key_id: Optional[str] = None) -> bytes:
    """Выбирает ключ по key_id из словаря/маппинга или использует переданный key."""
    if key_id is not None:
        if not isinstance(key_id, str) or not key_id.strip():
            raise ProtocolValidationError("key_id, если задан, должен быть непустой строкой")
        if isinstance(key, Mapping):
            if key_id not in key:
                raise ProtocolIntegrityError(f"Неизвестный key_id: {key_id!r}")
            return _derive_key_bytes(key[key_id])
        if key is None:
            raise ProtocolIntegrityError(
                f"Указан key_id={key_id!r}, но не передано хранилище ключей"
            )
    if isinstance(key, Mapping):
        raise TypeError("Для key без key_id передан Mapping вместо ключа")
    return _derive_key_bytes(key)  # type: ignore[arg-type]


# ============================================================================
# 2. Кодирование UTF-8, целостность (HMAC-SHA256) и транспорт Base64
# ============================================================================


def _encode_bytes(raw_utf8: ByteBuffer, k: ByteBuffer) -> List[int]:
    """Кодирует байты UTF-8 с ключом k (уже байтовый буфер, не str)."""
    _validate_byte_buffer(raw_utf8, "raw_utf8", allow_empty=True)
    _validate_byte_buffer(k, "k", allow_empty=False)

    k_len = len(k)
    return [
        ((byte_val ^ k[i % k_len]) + ((i * 7) & 0xFF)) & 0xFF
        for i, byte_val in enumerate(raw_utf8)
    ]


def encode_utf8_stream(text: str, key: KeyInput = None) -> List[int]:
    """Кодирует строку UTF-8 в обратимый поток байтов (0..255)."""
    if not isinstance(text, str):
        raise TypeError("text должен быть строкой")
    return _encode_bytes(text.encode("utf-8"), _derive_key_bytes(key))


def decode_utf8_bytes(stream: List[int], key: KeyInput = None) -> bytes:
    """Восстанавливает исходные байты UTF-8 из закодированного потока."""
    _validate_byte_stream(stream)
    k = _derive_key_bytes(key)
    k_len = len(k)
    return bytes(
        (((enc_val - ((i * 7) & 0xFF)) & 0xFF) ^ k[i % k_len])
        for i, enc_val in enumerate(stream)
    )


def decode_utf8_stream(stream: List[int], key: KeyInput = None) -> str:
    """Декодирует поток байтов обратно в строку UTF-8."""
    return decode_utf8_bytes(stream, key).decode("utf-8")


def encode_with_tag(
    text: str,
    key: Union[KeyInput, Mapping[str, KeyInput]] = None,
    *,
    key_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Кодирует текст UTF-8 и формирует HMAC-SHA256 тег целостности."""
    if not isinstance(text, str):
        raise TypeError("text должен быть строкой")
    k = _resolve_key(key, key_id=key_id)
    raw_utf8 = text.encode("utf-8")
    stream = _encode_bytes(raw_utf8, k)
    tag = hmac.new(k, raw_utf8, hashlib.sha256).digest()
    out: Dict[str, Any] = {"stream": stream, "tag": list(tag)}
    if key_id is not None:
        out["key_id"] = key_id
    return out


def decode_with_tag(
    packet: Dict[str, Any],
    key: Union[KeyInput, Mapping[str, KeyInput]] = None,
    *,
    key_id: Optional[str] = None,
) -> str:
    """Проверяет целостность пакета (HMAC-SHA256) и декодирует строку UTF-8."""
    if not isinstance(packet, dict):
        raise TypeError("packet должен быть словарём")
    if "stream" not in packet or "tag" not in packet:
        raise KeyError("packet должен содержать ключи 'stream' и 'tag'")

    effective_key_id = key_id if key_id is not None else packet.get("key_id")
    k = _resolve_key(key, key_id=effective_key_id)
    stream = _validate_byte_stream(packet["stream"])
    tag_bytes = bytes(_validate_byte_stream(packet["tag"]))

    expected_size = hashlib.sha256().digest_size
    if len(tag_bytes) != expected_size:
        raise ProtocolIntegrityError(
            f"Тег должен быть длиной {expected_size} байт, "
            f"получено {len(tag_bytes)}"
        )

    restored_bytes = decode_utf8_bytes(stream, k)
    expected_tag = hmac.new(k, restored_bytes, hashlib.sha256).digest()

    if not hmac.compare_digest(tag_bytes, expected_tag):
        logger.warning(
            "HMAC verification failed (key_id=%r, stream_len=%d)",
            effective_key_id,
            len(stream),
        )
        raise ProtocolIntegrityError("Проверка целостности не пройдена")

    # Декодируем UTF-8 только после успешной проверки HMAC
    return restored_bytes.decode("utf-8")


def to_printable(stream: List[int]) -> str:
    """Упаковывает список байтов (0..255) в ASCII-строку Base64."""
    _validate_byte_stream(stream)
    return base64.b64encode(bytes(stream)).decode("ascii")


def from_printable(s: str) -> List[int]:
    """Распаковывает ASCII-строку Base64 обратно в список байтов (0..255)."""
    if not isinstance(s, str):
        raise TypeError("Ожидалась строка Base64")
    return list(base64.b64decode(s.encode("ascii"), validate=True))


# ============================================================================
# 3. Контроль повторов (TTL-кэш) и кадр протокола обмена
# ============================================================================


class ExpiringNonceCache:
    """Потокобезопасный кэш использованных nonce с окном TTL и лимитом записей."""

    def __init__(self, ttl_seconds: float, max_entries: Optional[int] = None) -> None:
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
            raise TypeError("ttl_seconds должен быть числом")
        if ttl_seconds <= 0:
            raise ProtocolValidationError("ttl_seconds должен быть больше 0")

        if max_entries is not None:
            if type(max_entries) is not int or max_entries <= 0:
                raise ProtocolValidationError(
                    "max_entries должен быть положительным целым числом"
                )

        self.ttl_seconds: float = float(ttl_seconds)
        self.max_entries: Optional[int] = max_entries
        self._entries: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_locked(self, current_time: float) -> int:
        removed = 0
        while self._entries:
            _, expires_at = next(iter(self._entries.items()))
            if expires_at <= current_time:
                self._entries.popitem(last=False)
                removed += 1
            else:
                break
        return removed

    def purge(self, now: Optional[float] = None) -> int:
        """Удаляет все просроченные nonce относительно момента now и возвращает их число."""
        current_time = time.time() if now is None else now
        if isinstance(current_time, bool) or not isinstance(current_time, (int, float)):
            raise TypeError("now должен быть числом")

        with self._lock:
            return self._purge_locked(float(current_time))

    def check_and_add(self, nonce: str, *, now: Optional[float] = None) -> None:
        """Атомарно проверяет наличие nonce в активном окне и добавляет его при успехе."""
        if not isinstance(nonce, str) or not nonce.strip():
            raise ProtocolValidationError("nonce должен быть непустой строкой")

        current_time = time.time() if now is None else now
        if isinstance(current_time, bool) or not isinstance(current_time, (int, float)):
            raise TypeError("now должен быть числом")

        ts = float(current_time)
        with self._lock:
            self._purge_locked(ts)
            if nonce in self._entries:
                raise ProtocolReplayError(f"Обнаружен повтор пакета с nonce={nonce!r}")
            if self.max_entries is not None and len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[nonce] = ts + self.ttl_seconds

    def __contains__(self, nonce: object) -> bool:
        if not isinstance(nonce, str):
            return False
        with self._lock:
            self._purge_locked(time.time())
            return nonce in self._entries

    def add(self, nonce: str, *, now: Optional[float] = None) -> None:
        """Добавляет nonce в активное окно TTL, предварительно очищая просроченные записи."""
        if not isinstance(nonce, str) or not nonce.strip():
            raise ProtocolValidationError("nonce должен быть непустой строкой")

        current_time = time.time() if now is None else now
        if isinstance(current_time, bool) or not isinstance(current_time, (int, float)):
            raise TypeError("now должен быть числом")

        ts = float(current_time)
        with self._lock:
            self._purge_locked(ts)
            if nonce in self._entries:
                self._entries.pop(nonce)
            if self.max_entries is not None and len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[nonce] = ts + self.ttl_seconds

    def __len__(self) -> int:
        with self._lock:
            self._purge_locked(time.time())
            return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            self._purge_locked(time.time())
            return iter(list(self._entries.keys()))


@dataclass(frozen=True)
class PeerProtocolFrame:
    """Кадр протокола обмена между узлами с проверкой инвариантов, TTL и nonce."""

    sender: str
    recipient: str
    payload: str
    msg_type: str = "message"
    version: int = 1
    timestamp: float = field(default_factory=time.time)
    nonce: Optional[str] = None
    key_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate_invariants()

    def validate_invariants(self) -> None:
        """Проверяет типы, допустимые значения и инварианты полей кадра."""
        if type(self.version) is not int or self.version not in _SUPPORTED_VERSIONS:
            raise ProtocolValidationError(
                f"Неподдерживаемая версия протокола: {self.version!r}"
            )

        for field_name, val in (
            ("sender", self.sender),
            ("recipient", self.recipient),
            ("msg_type", self.msg_type),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ProtocolValidationError(
                    f"Поле '{field_name}' должно быть непустой строкой"
                )

        if self.sender == self.recipient:
            raise ProtocolValidationError(
                "Поля 'sender' и 'recipient' не должны совпадать"
            )

        if not isinstance(self.payload, str):
            raise TypeError("Поле 'payload' должно быть строкой")

        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, (int, float)):
            raise TypeError("Поле 'timestamp' должно быть числом")
        if self.timestamp < 0:
            raise ProtocolValidationError("Поле 'timestamp' не может быть отрицательным")

        if self.nonce is not None:
            if not isinstance(self.nonce, str) or not self.nonce.strip():
                raise ProtocolValidationError(
                    "Поле 'nonce', если задано, должно быть непустой строкой"
                )

        if self.key_id is not None:
            if not isinstance(self.key_id, str) or not self.key_id.strip():
                raise ProtocolValidationError(
                    "Поле 'key_id', если задано, должно быть непустой строкой"
                )

    def to_dict(self) -> Dict[str, Any]:
        """Преобразует кадр в канонический словарь."""
        self.validate_invariants()
        return {
            "version": self.version,
            "sender": self.sender,
            "recipient": self.recipient,
            "msg_type": self.msg_type,
            "timestamp": self.timestamp,
            "payload": self.payload,
            "nonce": self.nonce,
            "key_id": self.key_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PeerProtocolFrame":
        """Создаёт и валидирует кадр из словаря."""
        if not isinstance(data, dict):
            raise TypeError("Данные кадра должны быть словарём")
        required_keys = {"version", "sender", "recipient", "msg_type", "timestamp", "payload"}
        missing = required_keys - set(data.keys())
        if missing:
            raise KeyError(f"В кадре отсутствуют обязательные поля: {sorted(missing)}")

        return cls(
            sender=data["sender"],
            recipient=data["recipient"],
            payload=data["payload"],
            msg_type=data["msg_type"],
            version=data["version"],
            timestamp=data["timestamp"],
            nonce=data.get("nonce"),
            key_id=data.get("key_id"),
        )

    def to_signed_packet(
        self,
        key: Union[KeyInput, Mapping[str, KeyInput]] = None,
    ) -> Dict[str, Any]:
        """Упаковывает кадр в подписанный пакет со stream, tag и Base64-представлением."""
        canonical_json = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        packet = encode_with_tag(canonical_json, key=key, key_id=self.key_id)
        packet["b64_stream"] = to_printable(packet["stream"])
        return packet

    def to_wire_json(
        self,
        key: Union[KeyInput, Mapping[str, KeyInput]] = None,
        *,
        include_raw_stream: bool = False,
    ) -> str:
        """Сериализует подписанный пакет в компактную JSON-строку для сетевого обмена."""
        pkt = self.to_signed_packet(key=key)
        wire: Dict[str, Any] = {
            "b64_stream": pkt["b64_stream"],
            "tag": pkt["tag"],
        }
        if include_raw_stream:
            wire["stream"] = pkt["stream"]
        if "key_id" in pkt:
            wire["key_id"] = pkt["key_id"]
        return json.dumps(wire, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_wire_json(
        cls,
        raw_json: str,
        key: Union[KeyInput, Mapping[str, KeyInput]] = None,
        *,
        ttl_seconds: Optional[float] = None,
        now: Optional[float] = None,
        clock_skew_seconds: float = 5.0,
        seen_nonces: Optional[Union[ExpiringNonceCache, MutableSet[str]]] = None,
        require_nonce: bool = False,
    ) -> "PeerProtocolFrame":
        """Десериализует JSON-пакет из сети, проверяет подпись, TTL и nonce."""
        if not isinstance(raw_json, str):
            raise TypeError("raw_json должен быть строкой JSON")
        packet = json.loads(raw_json)
        if not isinstance(packet, dict):
            raise TypeError("JSON-пакет должен быть объектом (dict)")
        return cls.from_signed_packet(
            packet,
            key=key,
            ttl_seconds=ttl_seconds,
            now=now,
            clock_skew_seconds=clock_skew_seconds,
            seen_nonces=seen_nonces,
            require_nonce=require_nonce,
        )

    @classmethod
    def from_signed_packet(
        cls,
        packet: Dict[str, Any],
        key: Union[KeyInput, Mapping[str, KeyInput]] = None,
        *,
        ttl_seconds: Optional[float] = None,
        now: Optional[float] = None,
        clock_skew_seconds: float = 5.0,
        seen_nonces: Optional[Union[ExpiringNonceCache, MutableSet[str]]] = None,
        require_nonce: bool = False,
    ) -> "PeerProtocolFrame":
        """Проверяет подпись, TTL и уникальность nonce, затем возвращает PeerProtocolFrame."""
        if not isinstance(packet, dict):
            raise TypeError("packet должен быть словарём")

        if "stream" in packet:
            stream = _validate_byte_stream(packet["stream"])
        elif "b64_stream" in packet:
            stream = from_printable(packet["b64_stream"])
        else:
            raise KeyError("packet должен содержать 'stream' или 'b64_stream'")

        if "tag" not in packet:
            raise KeyError("packet должен содержать ключ 'tag'")

        if ttl_seconds is not None:
            if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
                raise TypeError("ttl_seconds должен быть числом")
            if ttl_seconds <= 0:
                raise ProtocolValidationError("ttl_seconds должен быть больше 0")

        pkt_key_id = packet.get("key_id")
        raw_json = decode_with_tag(
            {"stream": stream, "tag": packet["tag"]},
            key=key,
            key_id=pkt_key_id if isinstance(pkt_key_id, str) else None,
        )
        data = json.loads(raw_json)
        frame = cls.from_dict(data)

        current_time = time.time() if now is None else now
        if isinstance(current_time, bool) or not isinstance(current_time, (int, float)):
            raise TypeError("now должен быть числом")

        if frame.timestamp - current_time > clock_skew_seconds:
            logger.warning(
                "Future timestamp rejected (sender=%s, skew=%.3fs)",
                frame.sender,
                frame.timestamp - current_time,
            )
            raise ProtocolExpiredError("Временная метка кадра слишком далеко в будущем")

        if ttl_seconds is not None and (current_time - frame.timestamp) > ttl_seconds:
            logger.warning(
                "Expired frame rejected (sender=%s, age=%.3fs, ttl=%.3fs)",
                frame.sender,
                current_time - frame.timestamp,
                ttl_seconds,
            )
            raise ProtocolExpiredError(
                f"Срок жизни кадра истёк: возраст {current_time - frame.timestamp:.3f}с "
                f"превышает TTL {ttl_seconds:.3f}с"
            )

        if require_nonce and frame.nonce is None:
            raise ProtocolValidationError("Для пакета требуется непустой nonce")

        if seen_nonces is not None and frame.nonce is not None:
            if isinstance(seen_nonces, ExpiringNonceCache):
                try:
                    seen_nonces.check_and_add(frame.nonce, now=current_time)
                except ProtocolReplayError:
                    logger.warning(
                        "Replay detected in ExpiringNonceCache (sender=%s, nonce=%r)",
                        frame.sender,
                        frame.nonce,
                    )
                    raise
            else:
                if frame.nonce in seen_nonces:
                    logger.warning(
                        "Replay detected in seen_nonces set (sender=%s, nonce=%r)",
                        frame.sender,
                        frame.nonce,
                    )
                    raise ProtocolReplayError(
                        f"Обнаружен повтор пакета с nonce={frame.nonce!r}"
                    )
                seen_nonces.add(frame.nonce)

        return frame


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _self_test() -> None:
    text = "Проверка UTF-8: латынь, кириллица и символ — §."
    packet = encode_with_tag(text, key="canon-v7-key")

    # 1. Базовое кодирование/декодирование и ключи
    _check(decode_with_tag(packet, key="canon-v7-key") == text, "Ошибка декодирования")
    _check(decode_with_tag(encode_with_tag(text)) == text, "Ошибка ключа по умолчанию")

    packet_bytes_key = encode_with_tag(text, key=b"\x10\x20\x30")
    _check(
        decode_with_tag(packet_bytes_key, key=b"\x10\x20\x30") == text,
        "Ошибка бинарного ключа",
    )

    mv_key = memoryview(bytearray(b"\x10\x20\x30"))
    packet_mv_key = encode_with_tag(text, key=mv_key)
    _check(
        decode_with_tag(packet_mv_key, key=mv_key) == text,
        "Ошибка ключа memoryview",
    )

    empty_packet = encode_with_tag("", key="canon-v7-key")
    _check(decode_with_tag(empty_packet, key="canon-v7-key") == "", "Ошибка пустой строки")

    packet_empty_key = encode_with_tag(text, key=b"")
    _check(decode_with_tag(packet_empty_key, key=b"") == text, "Ошибка пустого ключа")

    # 2. Ротация ключей через key_id и keyring
    keyring = {"k1": "secret-key-1", "k2": b"secret-key-2"}
    rot_frame = PeerProtocolFrame(
        sender="node-a",
        recipient="node-b",
        payload="rotated-payload",
        timestamp=1_734_460_000.0,
        nonce="nonce-rot-1",
        key_id="k2",
    )
    wire_msg = rot_frame.to_wire_json(key=keyring)
    parsed_rot = PeerProtocolFrame.from_wire_json(
        wire_msg,
        key=keyring,
        ttl_seconds=30.0,
        now=1_734_460_005.0,
    )
    _check(parsed_rot == rot_frame, "Ошибка round-trip при ротации ключей")

    # 3. Ошибки целостности, формата и типов
    try:
        decode_with_tag(packet, key="wrong-key")
        _check(False, "Ожидалась ProtocolIntegrityError при неверном ключе")
    except ProtocolIntegrityError:
        pass

    bad = {"stream": packet["stream"][:], "tag": packet["tag"][:]}
    bad["stream"][0] ^= 0xFF
    try:
        decode_with_tag(bad, key="canon-v7-key")
        _check(False, "Ожидалась ProtocolIntegrityError при повреждённом потоке")
    except ProtocolIntegrityError:
        pass

    try:
        decode_with_tag({"stream": packet["stream"], "tag": [0] * 16}, key="canon-v7-key")
        _check(False, "Ожидалась ProtocolIntegrityError при неверной длине тега")
    except ProtocolIntegrityError:
        pass

    try:
        decode_with_tag({"stream": [256], "tag": [0] * 32}, key="canon-v7-key")
        _check(False, "Ожидался TypeError для элемента вне 0..255")
    except TypeError:
        pass

    printable = to_printable(packet["stream"])
    _check(from_printable(printable) == packet["stream"], "Ошибка round-trip Base64")

    try:
        from_printable("не base64!")
        _check(False, "Ожидалась ошибка для битого Base64")
    except (ValueError, TypeError, binascii.Error):
        pass

    # 4. TTL, ExpiringNonceCache и защита от повторов
    base_ts = 1_734_460_000.0
    frame = PeerProtocolFrame(
        sender="agent-alpha",
        recipient="agent-beta",
        payload=text,
        msg_type="handshake",
        version=1,
        timestamp=base_ts,
        nonce="nonce-001",
    )
    signed_pkt = frame.to_signed_packet(key="canon-v7-key")
    restored = PeerProtocolFrame.from_signed_packet(
        signed_pkt,
        key="canon-v7-key",
        ttl_seconds=30.0,
        now=base_ts + 5.0,
    )
    _check(restored == frame, "Восстановленный кадр не совпал с исходным")

    try:
        PeerProtocolFrame.from_signed_packet(
            signed_pkt,
            key="canon-v7-key",
            ttl_seconds=30.0,
            now=base_ts + 30.1,
        )
        _check(False, "Ожидалась ProtocolExpiredError при истечении TTL")
    except ProtocolExpiredError:
        pass

    cache = ExpiringNonceCache(ttl_seconds=30.0, max_entries=1024)
    PeerProtocolFrame.from_signed_packet(
        signed_pkt,
        key="canon-v7-key",
        ttl_seconds=30.0,
        now=base_ts + 2.0,
        seen_nonces=cache,
    )
    try:
        PeerProtocolFrame.from_signed_packet(
            signed_pkt,
            key="canon-v7-key",
            ttl_seconds=30.0,
            now=base_ts + 3.0,
            seen_nonces=cache,
        )
        _check(False, "Ожидалась ProtocolReplayError при повторе пакета")
    except ProtocolReplayError:
        pass

    removed = cache.purge(now=base_ts + 35.0)
    _check(removed == 1 and len(cache) == 0, "Просроченный nonce не очистился")

    # 5. Инварианты кадра
    try:
        PeerProtocolFrame(sender="same", recipient="same", payload="ping")
        _check(False, "Ожидалась ProtocolValidationError при одинаковых sender и recipient")
    except ProtocolValidationError:
        pass

    print("Все self-тесты пройдены.")


if __name__ == "__main__":
    _self_test()
