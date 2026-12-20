"""
Виконання ходів LangGraph незалежно від CLI та HTTP.
"""

import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import TypedDict, cast
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StreamableHttpConnection
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, StateSnapshot
from pydantic import BaseModel

from agents.langchain import RECURSION_LIMIT, build_graph
from config import (
    MAX_RETRIES,
    MCP_URL,
    MODEL,
    REASONING,
    SITE_URL,
    STATE_DB,
    TIMEOUT_SECONDS,
)
from domain import Approval, ApprovalAction, MessageRole, SavedReview
from guardrails import SESSION_ID, check_input, redact_pii, sanitize_output
from observability import save_metrics, setup_tracing
from trajectory_logger import TrajectoryLogger

MCP_SERVER_NAME = "arxiv"
REVIEW_PROMPT_NAME = "review_outline"


class GraphInput(TypedDict):
    """
    Повідомлення у форматі, який приймає LangGraph.
    """

    messages: Sequence[BaseMessage | tuple[str, str]]


class GraphResult(TypedDict, total=False):
    """
    Поля внутрішнього результату, потрібні сервісу.
    """

    content: str
    publication: str
    __interrupt__: Sequence[Interrupt]


class TurnResult(BaseModel):
    """
    Результат одного ходу без внутрішньої історії та службових повідомлень.
    """

    thread_id: str
    content: str = ""
    draft: SavedReview | None = None
    publication: str = ""
    publication_url: str | None = None

    @classmethod
    def from_state(cls, thread_id: str, state: GraphResult) -> TurnResult:
        """
        Перетворює паузу або завершену відповідь на спільний контракт клієнтів.
        """
        interruptions = state.get("__interrupt__", [])

        if interruptions:
            draft = SavedReview.model_validate(interruptions[0].value)
            content = sanitize_output(draft.content)
            return cls(thread_id=thread_id, content=content, draft=draft)

        publication = _publication_text(state.get("publication", ""))
        publication_url = None

        if publication.startswith(f"{SITE_URL}/reviews/"):
            publication_url = publication

        content = sanitize_output(state.get("content", ""))
        return cls(
            thread_id=thread_id,
            content=content,
            publication=publication,
            publication_url=publication_url,
        )


def _publication_text(raw: str) -> str:
    """
    Розпаковує JSON-відповідь MCP або залишає звичайний текст відмови.
    """
    try:
        value = json.loads(raw)
    except ValueError, TypeError:
        return raw

    if isinstance(value, str):
        return value

    return "Не вдалося опублікувати огляд"


@dataclass
class GraphSession:
    """
    Граф і ресурси, відкриті лише на час одного звернення до сервісу.
    """

    graph: CompiledStateGraph
    client: MultiServerMCPClient
    config: RunnableConfig
    thread_id: str
    logger: TrajectoryLogger

    async def state(self) -> StateSnapshot:
        """
        Читає checkpoint, не запускаючи модель повторно.
        """
        return await self.graph.aget_state(self.config)

    async def invoke(self, request: GraphInput | Command | None) -> TurnResult:
        """
        Виконує повідомлення або рішення й одразу нормалізує результат.
        """
        state = await self.graph.ainvoke(request, self.config)
        return TurnResult.from_state(self.thread_id, cast(GraphResult, state))


async def _resolve_thread_id(
    saver: AsyncSqliteSaver, thread_id: str | None, resume: bool
) -> str:
    """
    Для --resume без ID вибирає найновіший checkpoint, інакше зберігає явний ID.
    """
    if thread_id is not None:
        return thread_id

    if resume:
        async for checkpoint in saver.alist(None, limit=1):
            return checkpoint.config["configurable"]["thread_id"]

        raise ValueError("Немає збережених сесій для --resume")

    return str(uuid4())


async def delete_thread(thread_id: str) -> None:
    """
    Видаляє checkpoints і проміжні записи діалогу без запуску моделі чи MCP.
    """
    if not STATE_DB.is_file():
        return

    async with AsyncSqliteSaver.from_conn_string(str(STATE_DB)) as saver:
        await saver.setup()
        await saver.adelete_thread(thread_id)


async def _create_session(
    saver: AsyncSqliteSaver, thread_id: str, progress: BaseCallbackHandler | None
) -> GraphSession:
    """
    Підключає модель, MCP та callbacks до незмінної структури графа.
    """
    model = ChatOpenRouter(
        model=MODEL,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS * 1000,
        reasoning=REASONING,
    )
    client = MultiServerMCPClient(
        {
            MCP_SERVER_NAME: StreamableHttpConnection(
                url=MCP_URL, transport="streamable_http"
            )
        }
    )
    tools = await client.get_tools()

    logger = TrajectoryLogger()
    callbacks: list[BaseCallbackHandler] = [logger]

    if progress is not None:
        callbacks.append(progress)

    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": callbacks,
    }
    graph = build_graph(model, saver, tools)

    return GraphSession(graph, client, config, thread_id, logger)


@asynccontextmanager
async def open_session(
    thread_id: str | None, resume: bool, progress: BaseCallbackHandler | None
) -> AsyncGenerator[GraphSession]:
    """
    Обмежує час життя SQLite-checkpointer та контексту сесії одним викликом.
    """
    setup_tracing()

    async with AsyncSqliteSaver.from_conn_string(str(STATE_DB)) as saver:
        resolved_id = await _resolve_thread_id(saver, thread_id, resume)
        session = await _create_session(saver, resolved_id, progress)
        token = SESSION_ID.set(resolved_id)
        started = perf_counter()

        try:
            state = await session.state()

            if resume and not state.values:
                raise ValueError("Для thread_id немає збереженого стану")

            if not resume and state.values:
                raise ValueError(
                    "thread_id вже існує; використайте --resume або новий ID"
                )

            yield session
        finally:
            SESSION_ID.reset(token)

            if session.logger.usage:
                save_metrics("langgraph", started, session.logger.usage)


def _resume_input(state: StateSnapshot, message: str | None) -> GraphInput | None:
    """
    Не дозволяє новому тексту підмінити незавершений крок графа.
    """
    if state.next and message is not None:
        raise ValueError("Є незавершене виконання; спочатку використайте --resume без нового повідомлення")

    if not state.next and message is None:
        raise ValueError("Виконання завершено; передайте нове повідомлення разом із --resume")

    if message is None:
        return None

    return {"messages": [(MessageRole.USER, message)]}


async def _turn_input(
    session: GraphSession, message: str | None, resume: bool, allow_revision: bool
) -> GraphInput | None:
    """
    Готує початковий запит або продовження, знімаючи лише явно дозволене очікування чернетки.
    """
    if not resume:
        template = await session.client.get_prompt(
            MCP_SERVER_NAME, REVIEW_PROMPT_NAME, arguments={"question": message}
        )
        return {"messages": template}

    state = await session.state()
    revising_draft = message is not None and bool(state.interrupts)

    if allow_revision and revising_draft:
        rejection = Approval(action=ApprovalAction.REJECT)
        await session.invoke(Command(resume=rejection.model_dump()))
        state = await session.state()

    return _resume_input(state, message)


async def run_turn(
    message: str | None = None,
    *,
    thread_id: str | None = None,
    resume: bool = False,
    allow_revision: bool = False,
    progress: BaseCallbackHandler | None = None,
) -> TurnResult:
    """
    Передає повідомлення агентам; рішення про публікацію тут не приймається.
    """
    if not resume and message is None:
        raise ValueError("Для нової сесії потрібне повідомлення")

    if message is not None:
        message = redact_pii(check_input(message))

    async with open_session(thread_id, resume, progress) as session:
        request = await _turn_input(session, message, resume, allow_revision)
        return await session.invoke(request)


async def confirm_review(
    decision: Approval,
    *,
    thread_id: str | None = None,
    progress: BaseCallbackHandler | None = None,
) -> TurnResult:
    """
    Продовжує лише існуючу HITL-паузу через явне рішення людини.
    """
    async with open_session(thread_id, resume=True, progress=progress) as session:
        state = await session.state()

        if not state.interrupts:
            raise ValueError("Немає чернетки, що очікує підтвердження")

        command = Command(resume=decision.model_dump())
        return await session.invoke(command)
