"""Local redaction helpers for future LLM/log boundaries, without external services.

Regexes cover contacts and common Russian name forms. Supply known_names from
trusted CRM/session fields for uncommon/foreign names. This is a conservative
heuristic, not a guarantee of detecting every personal detail in arbitrary text.
Receipt contacts stay in the protected payment path; do not redact them in place.
"""

import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

EMAIL_MARKER = "[EMAIL]"
PHONE_MARKER = "[PHONE]"
NAME_MARKER = "[NAME]"
SECRET_MARKER = "[SECRET]"

_EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])")
_RUSSIAN_PHONE = re.compile(
    r"(?<![\w])(?:\+?7|8)[ \t().\-]*[0-9]{3}[ \t().\-]*[0-9]{3}"
    r"[ \t().\-]*[0-9]{2}[ \t().\-]*[0-9]{2}(?![\w])"
)
_INTERNATIONAL_PHONE = re.compile(r"(?<![\w])\+[1-9](?:[ \t().\-]*[0-9]){6,14}(?![0-9])")
_NATIONAL_PHONE = re.compile(
    r"(?<![\w])\(?[0-9]{3}[ \t().\-]*[0-9]{3}[ \t().\-]*[0-9]{2}"
    r"[ \t().\-]*[0-9]{2}(?![\w])"
)
_LABELLED_PHONE = re.compile(
    r"(?P<label>\b(?:телефон|тел\.?|phone|mobile)\s*[:=]\s*)"
    r"(?P<value>\+?[0-9](?:[ \t().\-]*[0-9]){6,14})(?![0-9])",
    re.IGNORECASE,
)
_WORD = r"[А-ЯЁA-Z][а-яёa-z]+(?:[-'][А-ЯЁA-Z]?[а-яёa-z]+)?"
_SURNAME = r"[А-ЯЁ][а-яё]+(?:ов|ев|ёв|ин|ын|ова|ева|ёва|ина|ына|ский|ская|цкий|цкая|ко|ук|юк|ич)"
_PATRONYMIC = r"[А-ЯЁ][а-яё]+(?:ович|евич|овна|евна|ична|ич)(?:а|у|ем|ой|е|и|ы)?"
_FULL_NAME = re.compile(
    rf"(?<!\w)(?:{_WORD}\s+{_WORD}\s+{_PATRONYMIC}(?:\s+{_SURNAME})?|"
    rf"{_WORD}\s+{_PATRONYMIC}\s+{_WORD})(?!\w)",
    re.IGNORECASE,
)
_INITIALS_NAME = re.compile(
    rf"(?<!\w)(?:{_WORD}\s+[А-ЯЁA-Z]\.\s*(?:[А-ЯЁA-Z]\.)?|"
    rf"[А-ЯЁA-Z]\.\s*(?:[А-ЯЁA-Z]\.\s*)?{_WORD})(?!\w)"
)
_COMMON_NAMES = (
    "Иван|Пётр|Петр|Александр|Алексей|Дмитрий|Сергей|Андрей|Михаил|Николай|Павел|"
    "Владимир|Евгений|Максим|Артём|Артем|Илья|Роман|Антон|Денис|Олег|Виктор|"
    "Мария|Анна|Елена|Ольга|Наталья|Наталия|Екатерина|Татьяна|Ирина|Светлана|"
    "Юлия|Дарья|Анастасия|Виктория|Полина|Ксения|Софья|Александра|Людмила|Валентина"
)
_TWO_PART_NAME = re.compile(
    rf"(?<!\w)(?:(?:{_COMMON_NAMES})\s+{_SURNAME}|{_SURNAME}\s+(?:{_COMMON_NAMES}))(?!\w)",
    re.IGNORECASE,
)
_LABELLED_NAME = re.compile(
    rf"(?P<label>(?i:\b(?:фио|ф\.и\.о\.|имя|получатель|покупатель|клиент|full_name|name)"
    rf"\s*[:=]\s*|\bменя\s+зовут\s+))(?P<value>(?i:{_WORD}(?:\s+{_WORD}){{0,2}}))"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[^\s,;\"']+")
_SECRET_ASSIGNMENT = re.compile(
    r"(?P<label>\b(?:[A-Z_]*TOKEN|[A-Z_]*API_KEY|password|secret|пароль)\s*[:=]\s*)"
    r"[\"']?[^\s,;\"']+[\"']?",
    re.IGNORECASE,
)
_INVISIBLE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_LOG_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)


def _normalize(value: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", value))


def redact_text(text: str, *, known_names: Iterable[str] = ()) -> str:
    """Return masked text; never store a reversible map of original values."""
    if not isinstance(text, str):
        raise TypeError("Передайте текст для обезличивания.")
    result = _normalize(text)
    result = _BEARER.sub("Bearer " + SECRET_MARKER, result)
    result = _SECRET_ASSIGNMENT.sub(lambda match: match["label"] + SECRET_MARKER, result)
    result = _EMAIL.sub(EMAIL_MARKER, result)
    for phone in (_INTERNATIONAL_PHONE, _RUSSIAN_PHONE, _NATIONAL_PHONE):
        result = phone.sub(PHONE_MARKER, result)
    result = _LABELLED_PHONE.sub(lambda match: match["label"] + PHONE_MARKER, result)
    names = sorted(
        {
            _normalize(name).strip()
            for name in known_names
            if isinstance(name, str) and name.strip()
        },
        key=len,
        reverse=True,
    )
    for name in names:
        if len(name.split()) > 1:
            pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in name.split()) + r"(?!\w)"
            result = re.sub(pattern, NAME_MARKER, result, flags=re.IGNORECASE)
    result = _LABELLED_NAME.sub(lambda match: match["label"] + NAME_MARKER, result)
    for name_pattern in (_FULL_NAME, _INITIALS_NAME, _TWO_PART_NAME):
        result = name_pattern.sub(NAME_MARKER, result)
    for name in names:
        if len(name.split()) == 1:
            result = re.sub(
                r"(?<!\w)" + re.escape(name) + r"(?!\w)", NAME_MARKER, result, flags=re.IGNORECASE
            )
    return result


def _key_marker(key: str, *, person: bool) -> str | None:
    normalized = re.sub(r"[\s_.-]", "", key).casefold()
    if any(
        secret in normalized
        for secret in ("token", "password", "secret", "apikey", "authorization")
    ):
        return SECRET_MARKER
    if normalized in {"email", "mail", "почта"}:
        return EMAIL_MARKER
    if normalized in {"phone", "telephone", "mobile", "телефон"}:
        return PHONE_MARKER
    if normalized in {
        "fullname",
        "firstname",
        "lastname",
        "middlename",
        "surname",
        "patronymic",
        "fio",
        "фио",
        "customername",
        "buyername",
        "recipientname",
    }:
        return NAME_MARKER
    if person and normalized in {"name", "имя"}:
        return NAME_MARKER
    return None


def redact_payload(value: Any, *, known_names: Iterable[str] = ()) -> Any:
    """Mask a JSON-like copy, including nested contacts, secrets and dictionary keys."""
    names = tuple(known_names)

    def visit(item: Any, *, person: bool = False) -> Any:
        if isinstance(item, str):
            return redact_text(item, known_names=names)
        if isinstance(item, Mapping):
            output = {}
            for key, child in item.items():
                if not isinstance(key, str):
                    continue
                marker = _key_marker(key, person=person)
                safe_key = redact_text(key, known_names=names)
                child_is_person = person or key.casefold() in {
                    "customer",
                    "buyer",
                    "recipient",
                    "person",
                    "contact",
                    "клиент",
                    "покупатель",
                }
                output[safe_key] = marker if marker else visit(child, person=child_is_person)
            return output
        if isinstance(item, (list, tuple)):
            return [visit(child, person=person) for child in item]
        if item is None or isinstance(item, (bool, int, float)):
            return item
        return "[REDACTED]"  # Never stringify arbitrary objects or exceptions.

    return visit(value)


class PIILogFilter(logging.Filter):
    """Attach to handlers that may receive customer text. No global logging changes."""

    def __init__(self, *, known_names: Iterable[str] = ()) -> None:
        super().__init__()
        self._known_names = tuple(known_names)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if not isinstance(record.msg, str):
                record.msg = redact_payload(record.msg, known_names=self._known_names)
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_payload(arg, known_names=self._known_names) for arg in record.args
                )
            elif isinstance(record.args, Mapping):
                record.args = redact_payload(record.args, known_names=self._known_names)
            rendered = record.getMessage()
        except Exception:
            rendered = "[REDACTED LOG]"
        record.msg = redact_text(rendered, known_names=self._known_names)
        record.args = ()
        # Exception messages, stack locals and custom logging extras can carry PII.
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        extras = {key: value for key, value in record.__dict__.items() if key not in _LOG_FIELDS}
        safe_extras = redact_payload(extras, known_names=self._known_names)
        record.__dict__.update(safe_extras)
        return True
