"""
Перевірки контексту діалогу, SQLite-resume та рішень публікації через сервіс і CLI.
"""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

import common
import main_langchain
import server
from agents import service
from agents.langchain import build_graph
from trajectory_logger import TrajectoryLogger


@pytest.fixture
def session_cli(tmp_path, monkeypatch):
    seen = []
    templates = []

    class Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            seen.append(messages)
            return super()._generate(messages, *args, **kwargs)

    models = iter(
        [
            Model(
                messages=iter(
                    [AIMessage(content="Ви маєте на увазі статтю DeepSeek-R1?")]
                )
            ),
            Model(
                messages=iter(
                    [AIMessage(content="Продовжую роботу зі статтею DeepSeek-R1.")]
                )
            ),
            Model(messages=iter([AIMessage(content="Відповідь у найновішій сесії.")])),
        ]
    )

    class MCP:
        def __init__(self, *args):
            pass

        async def get_tools(self):
            return []

        async def get_prompt(self, server, name, arguments):
            templates.append(arguments["question"])
            return [HumanMessage(content=arguments["question"])]

    monkeypatch.setattr(service, "ChatOpenRouter", lambda **kwargs: next(models))
    monkeypatch.setattr(service, "MultiServerMCPClient", MCP)
    monkeypatch.setattr(service, "STATE_DB", tmp_path / "state.db")
    monkeypatch.setattr(
        service,
        "TrajectoryLogger",
        lambda: TrajectoryLogger(tmp_path / "trajectory.json"),
    )
    monkeypatch.setattr(service, "save_metrics", lambda *args: None)
    monkeypatch.setattr(
        service,
        "build_graph",
        lambda model, saver, tools: build_graph(model, saver, tools, planned=False),
    )
    return seen, templates


def test_web_chat_preserves_clarification_context(session_cli):
    seen, templates = session_cli
    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Рев’ю DeepSeek-R1"})
        assert first.status_code == 200
        first = first.json()
        assert "DeepSeek-R1" in first["content"]

    with TestClient(server.app) as client:
        saved = client.get("/api/chats/" + first["thread_id"]).json()
        assert saved["messages"][0]["content"] == "Рев’ю DeepSeek-R1"
        assert saved["messages"][1]["content"] == first["content"]
        assert client.get("/api/chats").json()[0]["thread_id"] == first["thread_id"]
        second = client.post(
            "/api/chat",
            json={"thread_id": first["thread_id"], "message": "Так"},
        )
        assert second.status_code == 200
        assert second.json()["thread_id"] == first["thread_id"]
        assert "Продовжую" in second.json()["content"]
        assert second.json()["draft"] is None
        saved = client.get("/api/chats/" + first["thread_id"]).json()
        assert len(saved["messages"]) == 4
        assert saved["messages"][2]["content"] == "Так"
        approval = client.post(
            "/api/chat",
            json={"thread_id": first["thread_id"], "approval": {"action": "approve"}},
        )
        assert approval.status_code == 400

    assert len(templates) == 1
    assert any(message.content == "Так" for message in seen[-1])
    assert any("DeepSeek-R1" in str(message.content) for message in seen[-1])


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize("revise", [False, True])
def test_web_chat_publication_resumes_real_graph(
    session_cli, monkeypatch, action, revise
):
    from backend import reviews

    class Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = Model(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "transfer_to_writer_agent",
                            "args": {},
                            "id": "handoff",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_review",
                            "args": {"title": "Тестовий огляд", "content": "# Огляд"},
                            "id": "save",
                        }
                    ],
                ),
                AIMessage(content="Чернетку збережено"),
                AIMessage(content="Готово до підтвердження"),
            ]
        )
    )
    monkeypatch.setattr(service, "ChatOpenRouter", lambda **kwargs: model)
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    with TestClient(server.app) as client:
        first = client.post("/api/chat", json={"message": "Зроби рев’ю"})
        assert first.status_code == 200
        first = first.json()
        review_id = first["draft"]["url"].rsplit("/", 1)[1]
        assert reviews.get_review(review_id, "published") is None
        restored = client.get("/api/chats/" + first["thread_id"]).json()
        assert restored["draft"] == first["draft"]
        assert restored["busy"] is False
        assert any(event["agent"] == "Автор" for event in restored["events"])
        assert any(
            event["activity"] == "Зберігає чернетку" for event in restored["events"]
        )
        if revise:
            old_review_id = review_id
            model.messages = iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "transfer_to_writer_agent",
                                "args": {},
                                "id": "revise-handoff",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "save_review",
                                "args": {
                                    "title": "Оновлений огляд",
                                    "content": "# Скорочена чернетка",
                                },
                                "id": "revise-save",
                            }
                        ],
                    ),
                    AIMessage(content="Чернетку оновлено"),
                    AIMessage(content="Перевірте зміни"),
                ]
            )
            revised = client.post(
                "/api/chat",
                json={
                    "thread_id": first["thread_id"],
                    "message": "Скороти чернетку",
                },
            )
            assert revised.status_code == 200
            revised = revised.json()
            review_id = revised["draft"]["url"].rsplit("/", 1)[1]
            assert review_id != old_review_id
            assert revised["thread_id"] == first["thread_id"]
            assert reviews.get_review(old_review_id, "draft") is not None
            assert reviews.list_reviews() == []
            history = client.get("/api/chats/" + first["thread_id"]).json()["messages"]
            assert len(history) == 4
            assert history[1]["draft_url"].endswith(old_review_id)
            assert history[2]["content"] == "Скороти чернетку"

        second = client.post(
            "/api/chat",
            json={"thread_id": first["thread_id"], "approval": {"action": action}},
        )
        assert second.status_code == 200
        assert second.json()["draft"] is None
        assert bool(reviews.get_review(review_id, "published")) == (action == "approve")
        assert bool(second.json()["publication_url"]) == (action == "approve")


@pytest.mark.asyncio
async def test_resume_adds_reply_and_keeps_history(session_cli):
    seen, templates = session_cli
    question = "Зроби рев'ю на Deepseek R1"
    first = await main_langchain.run_test(question, thread_id="conversation")
    assert "Ви маєте на увазі" in first.content
    result = await main_langchain.run_test("Так", thread_id="conversation", resume=True)
    assert result.content == "Продовжую роботу зі статтею DeepSeek-R1."
    assert [message.content for message in seen[-1] if message.type == "human"] == [
        question,
        "Так",
    ]
    assert any(message.content == first.content for message in seen[-1])
    assert templates == [question]


@pytest.mark.asyncio
async def test_agent_service_returns_typed_result_without_console_output(
    session_cli, capsys
):
    result = await service.run_turn(
        "Рев’ю DeepSeek-R1", thread_id="service-conversation"
    )
    assert isinstance(result, service.TurnResult)
    assert "DeepSeek-R1" in result.content
    assert result.thread_id == "service-conversation"
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
async def test_completed_resume_requires_a_message(session_cli):
    seen, _ = session_cli
    await main_langchain.run_test("Питання", thread_id="conversation")
    with pytest.raises(ValueError, match="передайте нове повідомлення"):
        await main_langchain.run_test(thread_id="conversation", resume=True)

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_resume_without_sessions_has_clear_error(session_cli):
    with pytest.raises(ValueError, match="Немає збережених сесій"):
        await main_langchain.run_test("Так", resume=True)


@pytest.mark.asyncio
async def test_resume_uses_most_recent_thread(session_cli):
    seen, _ = session_cli
    await main_langchain.run_test("Перше питання", thread_id="older")
    await main_langchain.run_test("Нове питання", thread_id="latest")
    result = await main_langchain.run_test("Так", resume=True)
    assert result.content == "Відповідь у найновішій сесії."
    assert [message.content for message in seen[-1] if message.type == "human"] == [
        "Нове питання",
        "Так",
    ]


@pytest.mark.asyncio
async def test_pending_approval_resumes_without_a_new_message(session_cli, monkeypatch):
    class Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = Model(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "transfer_to_writer_agent",
                            "args": {},
                            "id": "handoff",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_review",
                            "args": {"title": "Review", "content": "Чернетка"},
                            "id": "save",
                        }
                    ],
                ),
                AIMessage(content="Чернетку збережено"),
                AIMessage(content="Готово"),
            ]
        )
    )
    confirmation = AsyncMock(return_value={"action": "reject"})
    monkeypatch.setattr(service, "ChatOpenRouter", lambda **kwargs: model)
    monkeypatch.setattr(main_langchain, "confirm_publication", confirmation)
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    response = await main_langchain.run_test(
        "Зроби рев’ю", thread_id="pending", pause=True
    )
    assert response.draft
    with pytest.raises(ValueError, match="незавершене виконання"):
        await main_langchain.run_test("Так", resume=True)

    confirmation.assert_not_awaited()
    response = await main_langchain.run_test(resume=True)
    assert response.publication == "Публікацію відхилено"
    confirmation.assert_awaited_once()
