from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import server
from backend import chat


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
    monkeypatch.setattr(chat, "run_test", run)
    with TestClient(server.app) as client:
        assert client.post("/api/chat", json=body).status_code == 422
    run.assert_not_called()


def test_chat_requires_explicit_publication_decision(monkeypatch):
    draft = {"title": "Огляд", "content": "# Чернетка", "url": "/drafts/" + "a" * 32}
    run = AsyncMock(
        side_effect=[
            {"__interrupt__": [SimpleNamespace(value=draft)]},
            {"content": "# Чернетка", "publication": "Публікацію відхилено"},
        ]
    )
    monkeypatch.setattr(chat, "run_test", run)
    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Зроби рев’ю"}).json()
        assert first["draft"]["url"] == draft["url"]
        assert first["publication"] == ""
        assert run.call_args.kwargs["pause"] is True
        assert run.call_args.kwargs["approval"] is None
        second = client.post(
            "/api/chat",
            json={"thread_id": first["thread_id"], "approval": {"action": "reject"}},
        )
        assert second.status_code == 200
        assert second.json()["draft"] is None
        assert second.json()["publication"] == "Публікацію відхилено"
        assert run.call_args.kwargs["approval"]["action"] == "reject"


def test_chat_errors_are_reported_without_provider_details(monkeypatch):
    monkeypatch.setattr(chat, "run_test", AsyncMock(side_effect=RuntimeError("secret")))
    with TestClient(server.app) as client:
        response = client.post("/api/chat", json={"message": "Питання"})
    assert response.status_code == 502
    assert "secret" not in response.text


def test_chat_history_survives_new_client_and_keeps_sessions_separate(monkeypatch):
    run = AsyncMock(
        side_effect=[{"content": "Перша відповідь"}, {"content": "Друга відповідь"}]
    )
    monkeypatch.setattr(chat, "run_test", run)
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
    monkeypatch.setattr(chat, "run_test", run)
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


def test_agent_messages_render_safe_markdown_including_saved_history(monkeypatch):
    run = AsyncMock(
        return_value={
            "content": "# Заголовок\n\n- Пункт\n\n[Джерело](https://arxiv.org)\n\n<script>alert(1)</script>\n[атака](javascript:alert(1))"
        }
    )
    monkeypatch.setattr(chat, "run_test", run)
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
    async def run(**kwargs):
        assert kwargs["resume"] is False
        kwargs["progress"].on_chat_model_start(
            {}, [], run_id="model", metadata={"agent_name": "research_agent"}
        )
        return {"content": "Знайдено джерело"}

    monkeypatch.setattr(chat, "run_test", run)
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

    async def run(**kwargs):
        kwargs["progress"].on_tool_start(
            {"name": "get_paper_content"},
            "",
            run_id="read",
            metadata={"agent_name": "analysis_agent"},
        )
        entered.set()
        await asyncio.to_thread(release.wait, 5)
        return {"content": "Прочитано"}

    monkeypatch.setattr(chat, "run_test", run)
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
            assert not task.done()
        finally:
            release.set()
        assert task.result().status_code == 200
