"""
HTTP-адаптер чату: валідація запиту, запуск сервісу й збереження відповіді.
"""

import asyncio
import logging
from typing import Self
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agents.service import TurnResult, confirm_review, delete_thread, run_turn
from backend import chats
from backend.progress import ProgressCallback
from backend.web import markdown
from domain import (
    Approval,
    ApprovalAction,
    ChatRecord,
    ChatSummary,
    ChatTurnResponse,
    DraftLink,
    MessageRole,
    ThreadReference,
)
from guardrails import sanitize_output

router = APIRouter()
lock = asyncio.Lock()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """
    Один хід містить повідомлення або рішення щодо чернетки, але не обидва.
    """

    model_config = ConfigDict(extra="forbid")

    message: str | None = Field(default=None, min_length=1, max_length=100_000)
    thread_id: UUID | None = None
    approval: Approval | None = None

    @model_validator(mode="after")
    def validate_turn(self) -> Self:
        """
        Не дозволяє змішати нове повідомлення з підтвердженням публікації.
        """
        has_message = self.message is not None
        has_decision = self.approval is not None

        if has_message == has_decision:
            raise ValueError("Передайте повідомлення або рішення щодо публікації")

        if has_decision and self.thread_id is None:
            raise ValueError("Для підтвердження потрібен thread_id")

        return self

    def history_text(self) -> str:
        """
        Повертає зрозумілий запис дії для історії без технічного JSON рішення.
        """
        if self.message is not None:
            return self.message

        assert self.approval is not None

        if self.approval.action == ApprovalAction.REJECT:
            return "Відхилити публікацію"

        return "Підтвердити публікацію"


class NewChat(BaseModel):
    """
    Назва нової розмови до запуску першого дослідження.
    """

    title: str = Field(min_length=1, max_length=100)


def _load_chat(thread_id: str) -> ChatRecord:
    """
    Завантажує чат і прибирає застарілу ознаку зайнятості після зупинки сервера.
    """
    item = chats.get_chat(thread_id)

    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Чат не знайдено")

    interrupted = item.busy and not lock.locked()

    if interrupted:
        error = "Виконання перервано після зупинки сервера"
        chats.fail(thread_id, error)
        item.busy = False
        item.error = error

    return item


def _turn_response(turn: TurnResult) -> ChatTurnResponse:
    """
    Відбирає поля HTTP-контракту, не передаючи клієнту внутрішній об’єкт чернетки.
    """
    draft: DraftLink | None = None

    if turn.draft:
        draft = DraftLink(url=turn.draft.url, title=turn.draft.title)

    return ChatTurnResponse(
        thread_id=turn.thread_id,
        content=turn.content,
        draft=draft,
        publication=turn.publication,
        publication_url=turn.publication_url,
    )


async def _execute_request(request: ChatRequest, thread_id: str, has_history: bool) -> TurnResult:
    """
    Вибирає явну операцію сервісу; рішення людини не стає повідомленням моделі.
    """
    progress = ProgressCallback(thread_id)

    if request.approval is not None:
        return await confirm_review(
            request.approval,
            thread_id=thread_id,
            progress=progress
        )

    return await run_turn(
        request.message,
        thread_id=thread_id,
        resume=has_history,
        allow_revision=True,
        progress=progress,
    )


@router.get("/api/chats")
def list_chats() -> list[ChatSummary]:
    """
    Повертає назви розмов для бічної панелі.
    """
    return chats.list_chats()


@router.get("/api/chats/{thread_id}", response_model_exclude_none=True)
def get_chat(thread_id: UUID) -> ChatRecord:
    """
    Відновлює діалог і безпечно рендерить Markdown лише відповідей агента.
    """
    item = _load_chat(str(thread_id))

    for message in item.messages:
        if message.role == MessageRole.ASSISTANT:
            safe_content = sanitize_output(message.content)
            message.html = markdown.render(safe_content)

    return item


@router.post("/api/chats")
def create_chat(request: NewChat) -> ThreadReference:
    """
    Створює посилання на чат до довгого запиту, щоб клієнт міг читати прогрес.
    """
    thread_id = str(uuid4())
    chats.create(thread_id, sanitize_output(request.title))

    return ThreadReference(thread_id=thread_id)


@router.delete("/api/chats/{thread_id}")
async def delete_chat(thread_id: UUID) -> ThreadReference:
    """
    Видаляє розмову та стан агента після завершення поточного дослідження.
    """
    if lock.locked():
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Агент уже працює. Дочекайтеся відповіді."
        )

    async with lock:
        chat_id = str(thread_id)
        _load_chat(chat_id)
        await delete_thread(chat_id)
        chats.remove(chat_id)

    return ThreadReference(thread_id=chat_id)


@router.post("/api/chat")
async def chat(request: ChatRequest) -> ChatTurnResponse:
    """
    Послідовно виконує хід і зберігає його результат разом з історією.
    """
    if lock.locked():
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Агент уже працює. Дочекайтеся відповіді."
        )

    thread_id = str(request.thread_id or uuid4())

    async with lock:
        stored = chats.get_chat(thread_id)

        if request.thread_id is not None and stored is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Чат не знайдено")

        has_history = stored is not None and bool(stored.messages)
        history_text = sanitize_output(request.history_text())
        chats.begin(thread_id, history_text[:100])

        try:
            turn = await _execute_request(request, thread_id, has_history)
        except ValueError as error:
            chats.fail(thread_id, str(error))
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from None
        except Exception:
            chats.fail(thread_id, "Не вдалося отримати відповідь агента")
            logger.exception("Помилка виконання агента в чаті")
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Не вдалося отримати відповідь агента. Перевірте сервер і налаштування моделі.",
            ) from None

        result = _turn_response(turn)
        chats.finish(thread_id, history_text, result)

        return result
