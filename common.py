import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import questionary
from fastmcp import Client
from langsmith import traceable
from pydantic import TypeAdapter

from config import MAX_PAPER_RESULT_CHARS, MCP_URL
from guardrails import (
    RATE_LIMITER,
    SESSION_ID,
    Approval,
    ReviewIdArgs,
    authorize,
    check_input,
    redact_pii,
    sanitize_output,
)
from prompts import (
    EDITED_REVIEW_PATH_PROMPT,
    PUBLICATION_CHOICES,
    PUBLICATION_CONFIRMATION_PROMPT,
    PUBLICATION_MENU_HELP,
)

SAVED_REVIEW = ContextVar("saved_review", default=None)


@contextmanager
def capture_review():
    draft = {}
    token = SAVED_REVIEW.set(draft)
    try:
        yield draft
    finally:
        SAVED_REVIEW.reset(token)


def saved_review(messages) -> dict | None:
    # Шукаємо лише фактичне збереження в поточному ході, а не URL у відповіді моделі.
    for message in reversed(messages):
        if message.type == "human":
            break
        if message.type == "tool" and message.name == "save_review":
            try:
                draft = json.loads(message.content)
                ReviewIdArgs(review_id=draft["review_id"])
            except ValueError, KeyError, TypeError:
                continue
            if draft.get("status") == "draft":
                return draft
    return None


@traceable(name="guarded_mcp_call", run_type="tool")
async def call_tool(role: str, tool: str, arguments: dict, invoke=None):
    try:
        arguments = authorize(role, tool, arguments)
        RATE_LIMITER.check(SESSION_ID.get())
    except (ValueError, PermissionError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    if arguments.get("content") is not None:
        arguments["content"] = redact_pii(arguments["content"])
    if invoke is not None:
        payload = await invoke(arguments)
    else:
        async with Client(MCP_URL) as client:
            result = await client.call_tool(tool, arguments)
        payload = result.data
        if payload is None:
            payload = [getattr(block, "text", "") for block in result.content]
    payload = TypeAdapter(object).dump_python(payload, mode="json")
    if (
        invoke is not None
        and isinstance(payload, list)
        and all(
            isinstance(block, dict) and block.get("type") == "text" for block in payload
        )
    ):
        payload = "\n".join(block["text"] for block in payload)
    if invoke is not None and isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            pass
    if (
        tool == "save_review"
        and isinstance(payload, dict)
        and payload.get("status") == "draft"
    ):
        draft = SAVED_REVIEW.get()
        if draft is not None:
            draft.update(payload)
    text = json.dumps(payload, ensure_ascii=False)
    if tool == "get_paper_content":
        return redact_pii(check_input(text, max_length=MAX_PAPER_RESULT_CHARS))
    return redact_pii(check_input(text))


async def confirm_publication() -> dict:
    action = await questionary.select(
        PUBLICATION_CONFIRMATION_PROMPT,
        choices=[
            questionary.Choice(label, value=value)
            for label, value in PUBLICATION_CHOICES
        ],
        default="reject",
        instruction=PUBLICATION_MENU_HELP,
    ).ask_async()
    if action == "edit":
        filename = await questionary.path(EDITED_REVIEW_PATH_PROMPT).ask_async()
        if not filename:
            return {"action": "reject"}
        path = Path(filename)
        return Approval(
            action="edit", content=path.read_text(encoding="utf-8")
        ).model_dump()
    return {"action": action or "reject"}


@traceable(name="human_approved_publication")
async def publish(review_id: str, approved: bool | dict):
    content = None
    if isinstance(approved, dict):
        decision = Approval.model_validate(approved)
        if decision.action == "edit":
            if decision.content is None:
                raise ValueError("Для edit потрібен content")
            content = sanitize_output(check_input(decision.content))
        approved = decision.action in {"approve", "edit"}
    if approved is not True:
        return "Публікацію відхилено"
    return await call_tool(
        "publisher",
        "publish_review",
        {
            "review_id": review_id,
            "content": content,
            "approved": True,
        },
    )
