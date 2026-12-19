import asyncio
import json
import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend import chats
from backend.progress import ProgressCallback
from backend.web import markdown
from config import SITE_URL
from guardrails import Approval, sanitize_output
from main_langchain import run_test

router = APIRouter()
lock = asyncio.Lock()
logger = logging.getLogger(__name__)


@router.get("/api/chats")
def list_chats():
    return chats.list_chats()


@router.get("/api/chats/{thread_id}")
def get_chat(thread_id: UUID):
    item = chats.get_chat(str(thread_id))
    if item is None:
        raise HTTPException(404, "Чат не знайдено")
    if item["busy"] and not lock.locked():
        chats.fail(str(thread_id), "Виконання перервано після зупинки сервера")
        item = chats.get_chat(str(thread_id))
    for message in item["messages"]:
        if message["role"] == "assistant":
            message["html"] = markdown.render(sanitize_output(message["content"]))
    return item


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str | None = Field(default=None, min_length=1, max_length=100_000)
    thread_id: UUID | None = None
    approval: Approval | None = None

    @model_validator(mode="after")
    def validate_turn(self):
        if (self.message is None) == (self.approval is None):
            raise ValueError("Передайте повідомлення або рішення щодо публікації")
        if self.approval is not None and self.thread_id is None:
            raise ValueError("Для підтвердження потрібен thread_id")
        return self


class NewChat(BaseModel):
    title: str = Field(min_length=1, max_length=100)


@router.post("/api/chats")
def create_chat(request: NewChat):
    thread_id = str(uuid4())
    chats.create(thread_id, sanitize_output(request.title))
    return {"thread_id": thread_id}


@router.post("/api/chat")
async def chat(request: ChatRequest):
    if lock.locked():
        raise HTTPException(409, "Агент уже працює. Дочекайтеся відповіді.")
    thread_id = str(request.thread_id or uuid4())
    async with lock:
        stored = chats.get_chat(thread_id)
        if request.thread_id is not None and stored is None:
            raise HTTPException(404, "Чат не знайдено")
        message = request.message or (
            "Відхилити публікацію"
            if request.approval.action == "reject"
            else "Підтвердити публікацію"
        )
        chats.begin(thread_id, sanitize_output(message)[:100])
        try:
            response = await run_test(
                question=request.message,
                thread_id=thread_id,
                resume=bool(stored and stored["messages"]),
                pause=True,
                approval=request.approval.model_dump() if request.approval else None,
                progress=ProgressCallback(thread_id),
            )
        except ValueError as error:
            chats.fail(thread_id, str(error))
            raise HTTPException(400, str(error)) from None
        except Exception:
            chats.fail(thread_id, "Не вдалося отримати відповідь агента")
            logger.exception("Помилка виконання агента в чаті")
            raise HTTPException(
                502,
                "Не вдалося отримати відповідь агента. Перевірте сервер і налаштування моделі.",
            ) from None
    pending = response.get("__interrupt__")
    draft = pending[0].value if pending else None
    publication = response.get("publication", "") if not draft else ""
    try:
        publication = json.loads(publication)
    except ValueError, TypeError:
        pass
    publication_url = (
        publication
        if isinstance(publication, str)
        and publication.startswith(f"{SITE_URL}/reviews/")
        else None
    )
    result = {
        "thread_id": thread_id,
        "content": sanitize_output(
            draft["content"] if draft else response.get("content", "")
        ),
        "draft": {"url": draft["url"], "title": draft["title"]} if draft else None,
        "publication": publication
        if isinstance(publication, str)
        else "Не вдалося опублікувати огляд",
        "publication_url": publication_url,
    }
    chats.finish(thread_id, sanitize_output(message), result)
    return result
