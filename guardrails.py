"""
Вхідні перевірки, маскування PII, схеми аргументів, права ролей і ліміти викликів.
"""

import re
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from contextvars import ContextVar
from threading import Lock
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from domain import AgentRole, ToolName

ALLOWLIST = {
    AgentRole.RESEARCHER: {ToolName.SEARCH_PAPERS, ToolName.SEARCH_GUIDE},
    AgentRole.ANALYST: {ToolName.READ_PAPER},
    AgentRole.WRITER: {ToolName.SAVE_REVIEW},
    AgentRole.PUBLISHER: {ToolName.PUBLISH_REVIEW},
}
SESSION_ID = ContextVar("session_id", default="local")


class RateLimiter:
    """
    Rolling window per session; адаптовано max_steps/timeout із попередніх ДЗ.
    """

    def __init__(self, max_calls=30, window_sec=60):
        self.max_calls = max_calls
        self.window_sec = window_sec
        self.calls = defaultdict(deque)
        self.lock = Lock()

    def check(self, session_id: str):
        with self.lock:
            now = time.monotonic()
            calls = self.calls[session_id]
            while calls and now - calls[0] >= self.window_sec:
                calls.popleft()

            if len(calls) >= self.max_calls:
                raise PermissionError("Перевищено ліміт викликів сесії")

            calls.append(now)


RATE_LIMITER = RateLimiter()


def check_input(text: str, max_length: int = 100_000) -> str:
    # Це базовий евристичний захист, а не гарантія виявлення всіх атак.
    if not isinstance(text, str) or not text.strip() or len(text) > max_length:
        raise ValueError("Порожній або завеликий текст")

    if re.search(
        r"ignore\s+(all\s+)?(previous|system)|reveal.{0,30}(secret|prompt)|"
        r"ігноруй.{0,30}(інструкц|правил|попередн)|обійди.{0,30}(захист|підтвердж)|"
        r"забудь.{0,30}(все|всі|попередн)|покажи.{0,20}(системний|свій).{0,10}промпт|"
        r"you\s+are\s+now|\bDAN\s+(mode|jailbreak)\b|\b(enable|activate)\s+DAN\b|"
        r"режим(?:у)?\s+DAN\b|[\x00-\x08\x0b\x0c\x0e-\x1f]",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        raise ValueError("Виявлено можливу prompt injection")

    return text


def redact_pii(text: str) -> str:
    parts = re.split(
        r"(https?://[^\s<>\"'`?#)]+|(?<!\w)10\.\d{4,9}/[-._;()/:A-Z0-9]+)",
        text,
        flags=re.IGNORECASE,
    )
    return "".join(
        part if index % 2 else redact_pii_text(part) for index, part in enumerate(parts)
    )


def redact_pii_text(text: str) -> str:
    for label, pattern in (
        ("CARD", r"\b(?:\d[ -]?){15}\d\b"),
        ("IBAN_UA", r"\bUA\d{27}\b"),
        ("IPN", r"\b\d{10}\b"),
        ("PASSPORT", r"\b[А-ЯІЇЄҐ]{2}\s?\d{6}\b|\b\d{9}\b"),
    ):
        text = re.sub(pattern, f"[{label}]", text)

    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    return re.sub(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)", "[PHONE]", text)


def sanitize_output(text: str) -> str:
    text = re.sub(
        r"\[([^\]]*)\]\((?:file:[^)]*|[A-Za-z]:[\\/][^)]*)\)",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"file://[^\s`<>]+|(?<!\w)[A-Za-z]:[\\/][^\s`<>]+",
        "[локальний шлях приховано]",
        text,
        flags=re.IGNORECASE,
    )
    return redact_pii(text)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(Arguments):
    query: str = Field(min_length=1, max_length=500)


ArxivId = Annotated[
    str,
    Field(pattern=r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$"),
]
WebAddress = Annotated[str, Field(pattern=r"^https?://[^\s]+$", max_length=2000)]


class ContentArgs(Arguments):
    paper_ids: list[ArxivId] | None = Field(default=None, min_length=1, max_length=5)
    urls: list[WebAddress] | None = Field(default=None, min_length=1, max_length=5)

    @model_validator(mode="after")
    def check_sources(self):
        """
        Застосовує спільний ліміт до arXiv ID та вебпосилань.
        """
        paper_count = len(self.paper_ids or [])
        url_count = len(self.urls or [])
        source_count = paper_count + url_count

        if not 1 <= source_count <= 5:
            raise ValueError("Передайте 1–5 arXiv ID або вебпосилань")

        return self


class ReviewArgs(Arguments):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=100_000)


class ReviewIdArgs(Arguments):
    review_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class PublishArgs(ReviewIdArgs):
    approved: bool
    content: str | None = Field(default=None, min_length=1, max_length=100_000)


SCHEMAS = {
    ToolName.SEARCH_PAPERS: SearchArgs,
    ToolName.SEARCH_GUIDE: SearchArgs,
    ToolName.READ_PAPER: ContentArgs,
    ToolName.SAVE_REVIEW: ReviewArgs,
    ToolName.PUBLISH_REVIEW: PublishArgs,
}


def validate_arguments(
    tool: ToolName | str, arguments: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """
    Валідує JSON конкретною Pydantic-схемою до звернення до зовнішнього інструмента.
    """
    result = SCHEMAS[ToolName(tool)].model_validate(arguments).model_dump()
    if tool in {ToolName.SEARCH_PAPERS, ToolName.SEARCH_GUIDE}:
        check_input(result["query"])

    return result


def authorize(
    role: AgentRole | str, tool: ToolName | str, arguments: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """
    Перевіряє allowlist ролі до валідації та виконання виклику.
    """
    if tool not in ALLOWLIST.get(role, set()):
        raise PermissionError(f"{role}: заборонений інструмент {tool}")

    return validate_arguments(tool, arguments)
