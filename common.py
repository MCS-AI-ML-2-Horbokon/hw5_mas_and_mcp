"""
Захищені MCP-виклики та явне підтвердження публікації.
"""

import json
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import questionary
from fastmcp import Client
from langchain_core.messages import BaseMessage
from pydantic import JsonValue, TypeAdapter

from config import MAX_PAPER_RESULT_CHARS, MCP_URL
from domain import (
    AgentRole,
    Approval,
    ApprovalAction,
    ReviewCapture,
    ReviewStatus,
    SavedReview,
    ToolName,
)
from guardrails import (
    RATE_LIMITER,
    SESSION_ID,
    ReviewIdArgs,
    authorize,
    check_input,
    redact_pii,
    sanitize_output,
)
from observability import traced
from prompts import (
    EDITED_REVIEW_PATH_PROMPT,
    PUBLICATION_CHOICES,
    PUBLICATION_CONFIRMATION_PROMPT,
    PUBLICATION_MENU_HELP,
)

SAVED_REVIEW: ContextVar[ReviewCapture | None] = ContextVar(
    "saved_review", default=None
)
ToolExecutor = Callable[[dict[str, JsonValue]], Awaitable[object]]


@contextmanager
def capture_review() -> Generator[ReviewCapture]:
    """
    Збирає фактичну чернетку з вкладених викликів CrewAI без аналізу тексту відповіді.
    """
    captured = ReviewCapture()
    token = SAVED_REVIEW.set(captured)

    try:
        yield captured
    finally:
        SAVED_REVIEW.reset(token)


def saved_review(messages: Sequence[BaseMessage]) -> SavedReview | None:
    """
    Шукає успішне save_review лише після останнього повідомлення користувача.
    """
    for message in reversed(messages):
        if message.type == "human":
            break

        if message.type != "tool" or message.name != ToolName.SAVE_REVIEW:
            continue

        try:
            if not isinstance(message.content, str):
                continue

            payload = json.loads(message.content)
            ReviewIdArgs(review_id=payload["review_id"])
            draft = SavedReview.model_validate(payload)
        except ValueError, KeyError, TypeError:
            continue

        if draft.status == ReviewStatus.DRAFT:
            return draft

    return None


def _normalize_payload(payload: object, adapted: bool) -> JsonValue:
    """
    Приводить native MCP та LangChain text-blocks до одного JSON-представлення.
    """
    value = TypeAdapter(object).dump_python(payload, mode="json")
    text_blocks = isinstance(value, list) and all(
        isinstance(block, dict) and block.get("type") == "text" for block in value
    )

    if adapted and text_blocks:
        value = "\n".join(block["text"] for block in value)

    if adapted and isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    return value


def _capture_saved_review(tool: ToolName | str, payload: JsonValue) -> None:
    """
    Оновлює контекст лише за реальним результатом інструмента збереження.
    """
    if tool != ToolName.SAVE_REVIEW or not isinstance(payload, dict):
        return

    if payload.get("status") != ReviewStatus.DRAFT:
        return

    captured = SAVED_REVIEW.get()

    if captured is not None:
        captured.review = SavedReview.model_validate(payload)


@traced(name="guarded_mcp_call", run_type="tool")
async def call_tool(
    role: AgentRole | str,
    tool: ToolName | str,
    arguments: dict[str, JsonValue],
    invoke: ToolExecutor | None = None,
) -> str:
    """
    Перевіряє права й аргументи до виконання та повертає безпечний JSON-текст.
    """
    try:
        arguments = authorize(role, tool, arguments)
        RATE_LIMITER.check(SESSION_ID.get())
    except (ValueError, PermissionError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)

    content = arguments.get("content")

    if isinstance(content, str):
        arguments["content"] = redact_pii(content)

    if invoke is not None:
        raw_payload = await invoke(arguments)
    else:
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool, arguments)

        raw_payload = result.data

        if raw_payload is None:
            raw_payload = [getattr(block, "text", "") for block in result.content]

    payload = _normalize_payload(raw_payload, adapted=invoke is not None)
    _capture_saved_review(tool, payload)
    text = json.dumps(payload, ensure_ascii=False)

    if tool == ToolName.READ_PAPER:
        return redact_pii(check_input(text, max_length=MAX_PAPER_RESULT_CHARS))

    return redact_pii(check_input(text))


async def confirm_publication() -> Approval:
    """
    Читає явне рішення людини; скасування меню означає відмову від публікації.
    """
    choices = [
        questionary.Choice(label, value=value) for label, value in PUBLICATION_CHOICES
    ]
    action = await questionary.select(
        PUBLICATION_CONFIRMATION_PROMPT,
        choices=choices,
        default=ApprovalAction.REJECT,
        instruction=PUBLICATION_MENU_HELP,
    ).ask_async()

    if action != ApprovalAction.EDIT:
        return Approval(action=action or ApprovalAction.REJECT)

    filename = await questionary.path(EDITED_REVIEW_PATH_PROMPT).ask_async()

    if not filename:
        return Approval(action=ApprovalAction.REJECT)

    content = Path(filename).read_text(encoding="utf-8")
    return Approval(action=ApprovalAction.EDIT, content=content)


@traced(name="human_approved_publication")
async def publish(
    review_id: str, approved: bool | Approval | dict[str, JsonValue]
) -> str:
    """
    Приймає доменне рішення або resume-payload графа; відмова ніколи не викликає MCP.
    """
    content = None

    if not isinstance(approved, bool):
        decision = Approval.model_validate(approved)

        if decision.action == ApprovalAction.EDIT:
            if decision.content is None:
                raise ValueError("Для edit потрібен content")

            content = sanitize_output(check_input(decision.content))

        approved = decision.action in {ApprovalAction.APPROVE, ApprovalAction.EDIT}

    if approved is not True:
        return "Публікацію відхилено"

    return await call_tool(
        AgentRole.PUBLISHER,
        ToolName.PUBLISH_REVIEW,
        {"review_id": review_id, "content": content, "approved": True},
    )
