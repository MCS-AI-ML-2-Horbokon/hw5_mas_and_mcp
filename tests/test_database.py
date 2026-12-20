"""
Сумісність SQLAlchemy зі старою SQLite-схемою та відкат транзакцій.
"""

import json
import sqlite3
from contextlib import closing

import pytest
from sqlalchemy import insert

from backend import chats, database, reviews
from domain import ChatTurnResponse


@pytest.mark.asyncio
async def test_existing_sqlite_schema_and_history_are_preserved():
    review_id = "a" * 32
    thread_id = "existing-conversation"
    messages = [{"role": "user", "content": "Старе повідомлення"}]
    draft = {
        "url": f"http://localhost:8000/drafts/{review_id}",
        "title": "Старий огляд",
    }
    with closing(sqlite3.connect(database.REVIEW_DB)) as connection, connection:
        connection.executescript(
            "CREATE TABLE reviews (review_id TEXT PRIMARY KEY, title TEXT NOT NULL, "
            "content TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('draft','published')), "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "CREATE TABLE chats (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL, "
            "messages TEXT NOT NULL DEFAULT '[]', draft TEXT, busy INTEGER NOT NULL DEFAULT 0, "
            "error TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "CREATE TABLE chat_events (id INTEGER PRIMARY KEY, thread_id TEXT NOT NULL, "
            "agent TEXT NOT NULL, activity TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
        )
        connection.execute(
            "INSERT INTO reviews (review_id,title,content,status) VALUES (?,?,?,'draft')",
            (review_id, "Старий огляд", "Старий текст"),
        )
        connection.execute(
            "INSERT INTO chats (thread_id,title,messages,draft) VALUES (?,?,?,?)",
            (thread_id, "Стара розмова", json.dumps(messages), json.dumps(draft)),
        )
        before = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()

    saved = chats.get_chat(thread_id)
    assert saved is not None
    assert saved.draft is not None
    assert [
        message.model_dump(mode="json", exclude_none=True) for message in saved.messages
    ] == messages
    assert saved.draft.model_dump() == draft
    assert saved.busy is False
    await reviews.publish_review(review_id, True, "Погоджена редакція")
    stored_review = reviews.get_review(review_id, "published")
    assert stored_review is not None
    assert stored_review.content == "Погоджена редакція"
    new_review = await reviews.save_review("Новий огляд", "Новий текст")
    assert new_review.review_id != review_id

    chats.finish(
        thread_id,
        "Уточнення",
        ChatTurnResponse(
            thread_id=thread_id,
            content="Відповідь",
            publication="",
            draft=None,
            publication_url=None,
        ),
    )
    saved = chats.get_chat(thread_id)
    assert saved is not None
    assert saved.messages[0].model_dump(mode="json", exclude_none=True) == messages[0]
    assert len(saved.messages) == 3
    assert saved.draft is None
    with closing(sqlite3.connect(database.REVIEW_DB)) as connection:
        after = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()

    assert after == before


def test_database_transaction_rolls_back_on_failure():
    with pytest.raises(RuntimeError), database.transaction() as connection:
        connection.execute(
            insert(database.reviews_table).values(
                review_id="b" * 32,
                title="Не збережеться",
                content="Текст",
                status="draft",
            )
        )
        raise RuntimeError("Скасування транзакції")

    assert reviews.get_review("b" * 32, "draft") is None
