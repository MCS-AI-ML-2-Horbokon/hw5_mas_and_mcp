import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from config import REVIEW_DB, SITE_URL
from guardrails import ReviewIdArgs, sanitize_output, validate_arguments


@contextmanager
def database():
    with closing(sqlite3.connect(REVIEW_DB)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE IF NOT EXISTS reviews ("
            "review_id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL, "
            "status TEXT NOT NULL CHECK (status IN ('draft', 'published')), "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        yield connection


def get_review(review_id: str, status: str) -> dict | None:
    ReviewIdArgs(review_id=review_id)
    with database() as connection:
        row = connection.execute(
            "SELECT * FROM reviews WHERE review_id = ? AND status = ?",
            (review_id, status),
        ).fetchone()
    return dict(row) if row else None


def list_reviews() -> list[dict]:
    with database() as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT review_id, title FROM reviews WHERE status = 'published' ORDER BY rowid DESC"
            )
        ]


async def save_review(title: str, content: str) -> dict:
    """Створити окрему Markdown-чернетку в SQLite.

    title: назва до 200 символів; content: текст до 100000 символів.
    Кожен виклик створює новий review_id. Повертає текст, ID і вебпосилання
    на чернетку; наявні огляди не замінюються. Використовуй лише для запиту на рев'ю.
    """
    validate_arguments("save_review", {"title": title, "content": content})
    review_id = uuid4().hex
    title, content = sanitize_output(title), sanitize_output(content)
    with database() as connection:
        connection.execute(
            "INSERT INTO reviews (review_id, title, content, status) VALUES (?, ?, ?, 'draft')",
            (review_id, title, content),
        )
    return {
        "review_id": review_id,
        "title": title,
        "content": content,
        "status": "draft",
        "url": f"{SITE_URL}/drafts/{review_id}",
    }


async def publish_review(
    review_id: str,
    approved: bool,
    content: str | None = None,
) -> str:
    """Опублікувати збережену чернетку за review_id після HITL.

    approved має бути True. content задається лише для редакції, погодженої
    людиною; без нього публікується текст із бази. Повертає URL огляду.
    Невідомий ID відхиляється. Повторне підтвердження не створює дубліката.
    """
    validate_arguments(
        "publish_review",
        {"review_id": review_id, "approved": approved, "content": content},
    )
    if approved is not True:
        raise PermissionError("Немає підтвердження для цього огляду")
    with database() as connection:
        row = connection.execute(
            "SELECT content FROM reviews WHERE review_id = ?", (review_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Чернетку не знайдено")
        connection.execute(
            "UPDATE reviews SET content = ?, status = 'published' WHERE review_id = ?",
            (
                sanitize_output(content) if content is not None else row["content"],
                review_id,
            ),
        )
    return f"{SITE_URL}/reviews/{review_id}"
