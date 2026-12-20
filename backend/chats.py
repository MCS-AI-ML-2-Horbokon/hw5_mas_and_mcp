"""
Збереження розмов і подій дослідження через SQLAlchemy.
"""

from sqlalchemy import (
    Connection,
    Select,
    delete,
    func,
    insert,
    literal_column,
    select,
    update,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from backend.database import chats_table, events_table, transaction
from domain import (
    ChatEvent,
    ChatMessage,
    ChatRecord,
    ChatSummary,
    ChatTurnResponse,
    MessageRole,
)

RECENT_EVENT_LIMIT = 100


def list_chats() -> list[ChatSummary]:
    """
    Повертає короткий список для бічної панелі, від новіших розмов до старіших.
    """
    query = select(chats_table.c.thread_id, chats_table.c.title).order_by(
        chats_table.c.updated_at.desc(), literal_column("rowid").desc()
    )

    with transaction() as connection:
        rows = connection.execute(query).mappings()
        return [ChatSummary(**row) for row in rows]


def _recent_events_query(thread_id: str) -> Select:
    """
    Вибирає лише останні події; часовий порядок відновлює читач результату.
    """
    return (
        select(
            events_table.c.id,
            events_table.c.agent,
            events_table.c.activity,
            events_table.c.created_at,
        )
        .where(events_table.c.thread_id == thread_id)
        .order_by(events_table.c.id.desc())
        .limit(RECENT_EVENT_LIMIT)
    )


def get_chat(thread_id: str) -> ChatRecord | None:
    """
    Читає історію та події однією транзакцією; JSON декодує SQLAlchemy.
    """
    query = select(chats_table).where(chats_table.c.thread_id == thread_id)

    with transaction() as connection:
        row = connection.execute(query).mappings().first()

        if row is None:
            return None

        rows = connection.execute(_recent_events_query(thread_id)).mappings().all()
        events = [ChatEvent(**event) for event in reversed(rows)]
        item = ChatRecord(**row, events=events)

    return item


def create(thread_id: str, title: str) -> None:
    """
    Створює порожній чат, щоб його можна було відкрити до відповіді агента.
    """
    statement = insert(chats_table).values(thread_id=thread_id, title=title)

    with transaction() as connection:
        connection.execute(statement)


def remove(thread_id: str) -> None:
    """
    Видаляє історію чату та його події, зберігаючи незалежні огляди.
    """
    with transaction() as connection:
        connection.execute(
            delete(events_table).where(events_table.c.thread_id == thread_id)
        )
        connection.execute(
            delete(chats_table).where(chats_table.c.thread_id == thread_id)
        )


def add_event(thread_id: str, agent: str, activity: str) -> None:
    """
    Додає подію без текстів промптів і внутрішніх міркувань моделі.
    """
    statement = insert(events_table).values(
        thread_id=thread_id, agent=agent, activity=activity
    )

    with transaction() as connection:
        connection.execute(statement)


def begin(thread_id: str, title: str) -> None:
    """
    Позначає початок ходу й очищає події попереднього ходу, зберігаючи історію.
    """
    create_chat = sqlite_insert(chats_table).values(thread_id=thread_id, title=title)
    create_chat = create_chat.on_conflict_do_nothing(
        index_elements=[chats_table.c.thread_id]
    )
    clear_events = delete(events_table).where(events_table.c.thread_id == thread_id)
    mark_busy = (
        update(chats_table)
        .where(chats_table.c.thread_id == thread_id)
        .values(busy=True, error="")
    )

    with transaction() as connection:
        connection.execute(clear_events)
        connection.execute(create_chat)
        connection.execute(mark_busy)


def _agent_message(result: ChatTurnResponse) -> ChatMessage:
    """
    Об’єднує відповідь і статус публікації, зберігаючи посилання окремо від Markdown.
    """
    draft_url = None

    if result.draft:
        draft_url = result.draft.url

    response_parts = [result.content, result.publication]
    response_text = "\n\n".join(part for part in response_parts if part)

    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=response_text,
        url=result.publication_url,
        draft_url=draft_url,
    )


def _append_messages(
    connection: Connection, thread_id: str, message: str, result: ChatTurnResponse
) -> None:
    """
    Доповнює наявну історію парою повідомлень у межах зовнішньої транзакції.
    """
    query = select(chats_table.c.messages).where(chats_table.c.thread_id == thread_id)
    stored_messages = connection.execute(query).scalar_one()
    messages = [ChatMessage.model_validate(item) for item in stored_messages]
    user_message = ChatMessage(role=MessageRole.USER, content=message)
    messages = [*messages, user_message, _agent_message(result)]

    serialized_messages = [
        item.model_dump(mode="json", exclude_none=True) for item in messages
    ]
    serialized_draft = None

    if result.draft:
        serialized_draft = result.draft.model_dump(mode="json")

    statement = (
        update(chats_table)
        .where(chats_table.c.thread_id == thread_id)
        .values(
            messages=serialized_messages,
            draft=serialized_draft,
            busy=False,
            updated_at=func.current_timestamp(),
        )
    )
    connection.execute(statement)


def finish(thread_id: str, message: str, result: ChatTurnResponse) -> None:
    """
    Атомарно зберігає завершений хід разом із поточною чернеткою.
    """
    with transaction() as connection:
        _append_messages(connection, thread_id, message, result)


def fail(thread_id: str, error: str) -> None:
    """
    Знімає ознаку зайнятості, не видаляючи попередню розмову та чернетку.
    """
    statement = (
        update(chats_table)
        .where(chats_table.c.thread_id == thread_id)
        .values(busy=False, error=error)
    )

    with transaction() as connection:
        connection.execute(statement)
