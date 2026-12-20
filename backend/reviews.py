"""
Створення, читання та погоджена публікація рев’ю через SQLAlchemy.
"""

from uuid import uuid4

from sqlalchemy import insert, literal_column, select, update

from backend.database import reviews_table, transaction
from config import SITE_URL
from domain import ReviewRecord, ReviewStatus, ReviewSummary, SavedReview, ToolName
from guardrails import ReviewIdArgs, sanitize_output, validate_arguments


def get_review(review_id: str, status: ReviewStatus | str) -> ReviewRecord | None:
    """
    Повертає документ лише в запитаному статусі; невідомий ID не створює запису.
    """
    ReviewIdArgs(review_id=review_id)

    query = select(reviews_table).where(
        reviews_table.c.review_id == review_id,
        reviews_table.c.status == status,
    )

    with transaction() as connection:
        row = connection.execute(query).mappings().first()

    if row is None:
        return None

    record = ReviewRecord(**row)

    return record


def list_reviews() -> list[ReviewSummary]:
    """
    Повертає лише опубліковані документи для навігації сайту.
    """
    query = (
        select(reviews_table.c.review_id, reviews_table.c.title)
        .where(reviews_table.c.status == ReviewStatus.PUBLISHED)
        .order_by(literal_column("rowid").desc())
    )

    with transaction() as connection:
        return [ReviewSummary(**row) for row in connection.execute(query).mappings()]


async def save_review(title: str, content: str) -> SavedReview:
    """
    Створити окрему Markdown-чернетку в SQLite.

    title: назва до 200 символів; content: текст до 100000 символів.
    Кожен виклик створює новий review_id. Повертає текст, ID і вебпосилання
    на чернетку; наявні огляди не замінюються. Використовуй лише для запиту на рев'ю.
    """
    validate_arguments(ToolName.SAVE_REVIEW, {"title": title, "content": content})

    review_id = uuid4().hex
    title, content = sanitize_output(title), sanitize_output(content)
    statement = insert(reviews_table).values(
        review_id=review_id, title=title, content=content, status=ReviewStatus.DRAFT
    )

    with transaction() as connection:
        connection.execute(statement)

    return SavedReview(
        review_id=review_id,
        title=title,
        content=content,
        status=ReviewStatus.DRAFT,
        url=f"{SITE_URL}/drafts/{review_id}",
    )


async def publish_review(
    review_id: str,
    approved: bool,
    content: str | None = None,
) -> str:
    """
    Опублікувати збережену чернетку за review_id після HITL.

    approved має бути True. content задається лише для редакції, погодженої
    людиною; без нього публікується текст із бази. Повертає URL огляду.
    Невідомий ID відхиляється. Повторне підтвердження не створює дубліката.
    """
    validate_arguments(
        ToolName.PUBLISH_REVIEW,
        {"review_id": review_id, "approved": approved, "content": content},
    )

    if approved is not True:
        raise PermissionError("Немає підтвердження для цього огляду")

    query = select(reviews_table.c.content).where(
        reviews_table.c.review_id == review_id
    )

    with transaction() as connection:
        stored_content = connection.execute(query).scalar_one_or_none()

        if stored_content is None:
            raise ValueError("Чернетку не знайдено")

        published_content = stored_content
        if content is not None:
            published_content = sanitize_output(content)

        statement = (
            update(reviews_table)
            .where(reviews_table.c.review_id == review_id)
            .values(content=published_content, status=ReviewStatus.PUBLISHED)
        )
        connection.execute(statement)

    return f"{SITE_URL}/reviews/{review_id}"
