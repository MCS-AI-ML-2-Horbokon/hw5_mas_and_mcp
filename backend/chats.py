import json
from contextlib import contextmanager

from backend.reviews import database as review_database


@contextmanager
def database():
    with review_database() as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS chats ("
            "thread_id TEXT PRIMARY KEY, title TEXT NOT NULL, "
            "messages TEXT NOT NULL DEFAULT '[]', draft TEXT, "
            "busy INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '', "
            "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS chat_events (id INTEGER PRIMARY KEY, "
            "thread_id TEXT NOT NULL, agent TEXT NOT NULL, activity TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        yield connection


def list_chats():
    with database() as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT thread_id, title FROM chats ORDER BY updated_at DESC, rowid DESC"
            )
        ]


def get_chat(thread_id):
    with database() as connection:
        row = connection.execute(
            "SELECT * FROM chats WHERE thread_id = ?", (thread_id,)
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["messages"] = json.loads(item["messages"])
    item["draft"] = json.loads(item["draft"]) if item["draft"] else None
    item["busy"] = bool(item["busy"])
    with database() as connection:
        item["events"] = [
            dict(event)
            for event in connection.execute(
                "SELECT * FROM (SELECT id, agent, activity, created_at FROM chat_events "
                "WHERE thread_id = ? ORDER BY id DESC LIMIT 100) ORDER BY id",
                (thread_id,),
            )
        ]
    return item


def create(thread_id, title):
    with database() as connection:
        connection.execute(
            "INSERT INTO chats (thread_id, title) VALUES (?, ?)", (thread_id, title)
        )


def add_event(thread_id, agent, activity):
    with database() as connection:
        connection.execute(
            "INSERT INTO chat_events (thread_id, agent, activity) VALUES (?, ?, ?)",
            (thread_id, agent, activity),
        )


def begin(thread_id, title):
    with database() as connection:
        connection.execute("DELETE FROM chat_events WHERE thread_id = ?", (thread_id,))
        connection.execute(
            "INSERT OR IGNORE INTO chats (thread_id, title) VALUES (?, ?)",
            (thread_id, title),
        )
        connection.execute(
            "UPDATE chats SET busy = 1, error = '' WHERE thread_id = ?", (thread_id,)
        )


def finish(thread_id, message, result):
    with database() as connection:
        row = connection.execute(
            "SELECT messages FROM chats WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        messages = json.loads(row["messages"]) + [
            {"role": "user", "content": message},
            {
                "role": "assistant",
                "content": "\n\n".join(
                    filter(None, [result["content"], result["publication"]])
                ),
                "url": result["publication_url"],
                "draft_url": result["draft"]["url"] if result["draft"] else None,
            },
        ]
        connection.execute(
            "UPDATE chats SET messages = ?, draft = ?, busy = 0, "
            "updated_at = CURRENT_TIMESTAMP WHERE thread_id = ?",
            (
                json.dumps(messages, ensure_ascii=False),
                json.dumps(result["draft"]),
                thread_id,
            ),
        )


def fail(thread_id, error):
    with database() as connection:
        connection.execute(
            "UPDATE chats SET busy = 0, error = ? WHERE thread_id = ?",
            (error, thread_id),
        )
