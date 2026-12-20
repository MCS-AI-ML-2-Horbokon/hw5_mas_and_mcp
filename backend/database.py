"""
Спільна схема SQLite та короткі транзакції SQLAlchemy Core.
"""

from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock

from sqlalchemy import (
    JSON,
    URL,
    Boolean,
    CheckConstraint,
    Column,
    Connection,
    Engine,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.pool import NullPool

from config import REVIEW_DB
from domain import ReviewStatus

metadata = MetaData()
schema_lock = Lock()

reviews_table = Table(
    "reviews",
    metadata,
    Column("review_id", Text, primary_key=True),
    Column("title", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("created_at", Text, nullable=False, server_default=func.current_timestamp()),
    CheckConstraint(f"status IN ('{ReviewStatus.DRAFT}', '{ReviewStatus.PUBLISHED}')"),
)
chats_table = Table(
    "chats",
    metadata,
    Column("thread_id", Text, primary_key=True),
    Column("title", Text, nullable=False),
    Column("messages", JSON, nullable=False, server_default=text("'[]'")),
    Column("draft", JSON(none_as_null=True)),
    Column("busy", Boolean, nullable=False, server_default=text("0")),
    Column("error", Text, nullable=False, server_default=text("''")),
    Column("updated_at", Text, nullable=False, server_default=func.current_timestamp()),
)
events_table = Table(
    "chat_events",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("thread_id", Text, nullable=False),
    Column("agent", Text, nullable=False),
    Column("activity", Text, nullable=False),
    Column("created_at", Text, nullable=False, server_default=func.current_timestamp()),
)


@lru_cache(maxsize=8)
def get_engine(path: Path) -> Engine:
    """
    Створює таблиці лише за їх відсутності та не мігрує наявну схему.
    """
    url = URL.create("sqlite", database=str(path))
    engine = create_engine(url, poolclass=NullPool)

    with schema_lock:
        metadata.create_all(engine)

    return engine


@contextmanager
def transaction() -> Generator[Connection]:
    """
    Фіксує зміни при успіху або відкочує їх при помилці й закриває з’єднання.
    """
    engine = get_engine(REVIEW_DB)

    with engine.begin() as connection:
        yield connection
