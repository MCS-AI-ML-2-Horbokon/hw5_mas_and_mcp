"""
Перевірки HTTP-чату, історії, валідації, Markdown і видимості прогресу.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import server
from agents import service
from agents.service import TurnResult
from backend import chat


def stub_service(monkeypatch, states):
    responses = iter(states)

    async def invoke(message=None, **kwargs):
        return TurnResult.from_state(kwargs["thread_id"], next(responses))

    run = AsyncMock(side_effect=invoke)
    monkeypatch.setattr(chat, "run_turn", run)
    monkeypatch.setattr(chat, "confirm_review", run)
    return run


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "Привіт", "thread_id": "invalid"},
        {"approval": {"action": "approve"}},
        {"message": "Привіт", "approval": {"action": "approve"}},
    ],
)
def test_invalid_chat_request_does_not_run_agent(monkeypatch, body):
    run = AsyncMock()
    monkeypatch.setattr(chat, "run_turn", run)
    with TestClient(server.app) as client:
        assert client.post("/api/chat", json=body).status_code == 422

    run.assert_not_called()


def test_chat_requires_explicit_publication_decision(monkeypatch):
    draft = {
        "review_id": "a" * 32,
        "status": "draft",
        "title": "Огляд",
        "content": "# Чернетка",
        "url": "/drafts/" + "a" * 32,
    }
    run = stub_service(
        monkeypatch,
        [
            {"__interrupt__": [SimpleNamespace(value=draft)]},
            {"content": "# Чернетка", "publication": "Публікацію відхилено"},
        ],
    )
    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Зроби рев’ю"}).json()
        assert first["draft"]["url"] == draft["url"]
        assert first["publication"] == ""
        assert run.call_args.kwargs["allow_revision"] is True
        second = client.post(
            "/api/chat",
            json={"thread_id": first["thread_id"], "approval": {"action": "reject"}},
        )
        assert second.status_code == 200
        assert second.json()["draft"] is None
        assert second.json()["publication"] == "Публікацію відхилено"
        assert run.call_args.args[0].action == "reject"


def test_chat_errors_are_reported_without_provider_details(monkeypatch):
    monkeypatch.setattr(chat, "run_turn", AsyncMock(side_effect=RuntimeError("secret")))
    with TestClient(server.app) as client:
        response = client.post("/api/chat", json={"message": "Питання"})

    assert response.status_code == 502
    assert "secret" not in response.text


def test_chat_history_survives_new_client_and_keeps_sessions_separate(monkeypatch):
    stub_service(
        monkeypatch, [{"content": "Перша відповідь"}, {"content": "Друга відповідь"}]
    )
    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Перша тема"}).json()
        second = client.post("/api/chat", json={"message": "Друга тема"}).json()

    with TestClient(server.app) as client:
        assert len(client.get("/api/chats").json()) == 2
        saved = client.get("/api/chats/" + first["thread_id"]).json()
        assert saved["title"] == "Перша тема"
        assert [message["content"] for message in saved["messages"]] == [
            "Перша тема",
            "Перша відповідь",
        ]
        saved = client.get("/api/chats/" + second["thread_id"]).json()
        assert saved["messages"][1]["content"] == "Друга відповідь"


def test_unknown_chat_is_not_resumed(monkeypatch):
    from uuid import uuid4

    run = AsyncMock()
    monkeypatch.setattr(chat, "run_turn", run)
    with TestClient(server.app) as client:
        thread_id = str(uuid4())
        assert client.get("/api/chats/" + thread_id).status_code == 404
        assert (
            client.post(
                "/api/chat", json={"thread_id": thread_id, "message": "Так"}
            ).status_code
            == 404
        )

    run.assert_not_called()


def test_delete_empty_chat_without_checkpoint_database(tmp_path, monkeypatch):
    state_db = tmp_path / "agent_state.db"
    monkeypatch.setattr(service, "STATE_DB", state_db)

    with TestClient(server.app) as client:
        created = client.post("/api/chats", json={"title": "Порожній чат"}).json()
        response = client.delete("/api/chats/" + created["thread_id"])
        assert response.status_code == 200
        assert client.get("/api/chats").json() == []

    assert not state_db.exists()


@pytest.mark.asyncio
async def test_delete_chat_removes_history_events_and_checkpoints_only(tmp_path, monkeypatch):
    from langchain_core.runnables import RunnableConfig

    from backend import chats, reviews

    state_db = tmp_path / "agent_state.db"
    monkeypatch.setattr(service, "STATE_DB", state_db)
    stub_service(monkeypatch, [{"content": "Відповідь"}])
    publication = await reviews.save_review("Огляд", "Текст")
    await reviews.publish_review(publication.review_id, True)

    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Дослідження"}).json()
        other = client.post("/api/chats", json={"title": "Інша розмова"}).json()
        thread_id = first["thread_id"]
        chats.add_event(thread_id, "Дослідник", "Шукає джерела")
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
        }
        other_config: RunnableConfig = {
            "configurable": {"thread_id": other["thread_id"], "checkpoint_ns": ""}
        }

        async with AsyncSqliteSaver.from_conn_string(str(state_db)) as saver:
            config = await saver.aput(config, empty_checkpoint(), {}, {})
            await saver.aput(other_config, empty_checkpoint(), {}, {})
            await saver.aput_writes(config, [("test", "pending")], "task")

        response = client.delete("/api/chats/" + thread_id)
        assert response.status_code == 200
        assert client.get("/api/chats/" + thread_id).status_code == 404
        assert client.delete("/api/chats/" + thread_id).status_code == 404
        assert client.get("/api/chats").json() == [
            {"thread_id": other["thread_id"], "title": "Інша розмова"}
        ]
        assert client.get("/api/reviews/" + publication.review_id).status_code == 200

    async with AsyncSqliteSaver.from_conn_string(str(state_db)) as saver:
        assert await saver.aget_tuple(config) is None
        assert await saver.aget_tuple(other_config) is not None
        async with saver.conn.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id = ?", (thread_id,)
        ) as cursor:
            assert await cursor.fetchone() == (0,)

    from sqlalchemy import func, select

    from backend.database import events_table, transaction

    with transaction() as connection:
        count = connection.scalar(
            select(func.count())
            .select_from(events_table)
            .where(events_table.c.thread_id == thread_id)
        )
        assert count == 0


def test_agent_messages_render_safe_markdown_including_saved_history(monkeypatch):
    stub_service(
        monkeypatch,
        [
            {
                "content": "# Заголовок\n\n- Пункт\n\n[Джерело](https://arxiv.org)\n\n<script>alert(1)</script>\n[атака](javascript:alert(1))"
            }
        ],
    )
    with TestClient(server.app) as client:
        result = client.post("/api/chat", json={"message": "**Мій текст**"}).json()

    with TestClient(server.app) as client:
        messages = client.get("/api/chats/" + result["thread_id"]).json()["messages"]

    assert "html" not in messages[0]
    assert messages[0]["content"] == "**Мій текст**"
    html = messages[1]["html"]
    assert "<h1>Заголовок</h1>" in html
    assert "<li>Пункт</li>" in html
    assert 'href="https://arxiv.org"' in html
    assert "<script>" not in html
    assert 'href="javascript:' not in html


def test_precreated_chat_starts_new_graph_and_exposes_progress(monkeypatch):
    async def run(message, **kwargs):
        assert kwargs["resume"] is False
        kwargs["progress"].on_chat_model_start(
            {}, [], run_id="model", metadata={"agent_name": "research_agent"}
        )
        return TurnResult(thread_id=kwargs["thread_id"], content="Знайдено джерело")

    monkeypatch.setattr(chat, "run_turn", run)
    with TestClient(server.app) as client:
        created = client.post("/api/chats", json={"title": "Перша розмова"}).json()
        result = client.post(
            "/api/chat", json={"thread_id": created["thread_id"], "message": "Питання"}
        )
        assert result.status_code == 200
        saved = client.get("/api/chats/" + created["thread_id"]).json()
        assert saved["events"][0]["agent"] == "Дослідник"
        assert saved["events"][0]["activity"] == "Добирає джерела"


def test_progress_is_visible_before_agent_finishes(monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()

    async def run(message, **kwargs):
        kwargs["progress"].on_tool_start(
            {"name": "get_paper_content"},
            "",
            run_id="read",
            metadata={"agent_name": "analysis_agent"},
        )
        entered.set()
        await asyncio.to_thread(release.wait, 5)
        return TurnResult(thread_id=kwargs["thread_id"], content="Прочитано")

    monkeypatch.setattr(chat, "run_turn", run)
    with TestClient(server.app) as client, ThreadPoolExecutor() as pool:
        thread_id = client.post("/api/chats", json={"title": "Дослідження"}).json()[
            "thread_id"
        ]
        task = pool.submit(
            client.post,
            "/api/chat",
            json={"thread_id": thread_id, "message": "Прочитай статтю"},
        )
        try:
            assert entered.wait(5)
            saved = client.get("/api/chats/" + thread_id).json()
            assert saved["busy"] is True
            assert saved["events"][-1]["agent"] == "Аналітик"
            assert saved["events"][-1]["activity"] == "Читає текст статті"
            assert client.delete("/api/chats/" + thread_id).status_code == 409
            assert not task.done()
        finally:
            release.set()

        assert task.result().status_code == 200
