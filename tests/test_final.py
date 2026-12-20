"""
Інтеграційні перевірки спільного сервера, RAG, захисту та збереження стану.
"""

import json
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

import common
import guardrails
import server
from agents import langchain as main_langchain
from agents.planning import Plan, ReplanDecision, build_analysis
from backend import mcp as mcp_tools
from backend import reviews, web
from backend.knowledge import GUIDE, search_knowledge
from trajectory_logger import TrajectoryLogger


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "index.html").write_text(
        '<html><div id="root"></div></html>', encoding="utf-8"
    )
    monkeypatch.setattr(web, "frontend", frontend)
    monkeypatch.setattr(common, "RATE_LIMITER", guardrails.RateLimiter(1000))


def test_site_and_mcp_share_application():
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(server.app) as client:

        def rpc(method, params):
            response = client.post(
                "/mcp",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            )
            assert response.status_code == 200
            return response.json()["result"]

        assert client.get("/").status_code == 200
        assert len(rpc("tools/list", {})["tools"]) == 5
        result = rpc(
            "tools/call",
            {
                "name": "save_review",
                "arguments": {"title": "Shared server", "content": "# Shared server"},
            },
        )
        draft = json.loads(result["content"][0]["text"])
        review_id = draft["review_id"]
        assert client.get("/drafts/" + review_id).status_code == 200
        assert client.get("/reviews/" + review_id).status_code == 404
        assert client.get("/api/reviews").json() == []
        assert client.get("/api/drafts/" + review_id).json()["status"] == "draft"
        assert client.get("/api/reviews/" + review_id).status_code == 404
        result = rpc(
            "tools/call",
            {
                "name": "publish_review",
                "arguments": {"review_id": review_id, "approved": True},
            },
        )
        assert not result.get("isError", False)
        assert (
            "http://localhost:8000/reviews/" + review_id in result["content"][0]["text"]
        )
        response = client.get("/reviews/" + review_id)
        assert response.status_code == 200
        assert 'id="root"' in response.text
        assert (
            client.get("/api/reviews/" + review_id).json()["html"]
            == "<h1>Shared server</h1>\n"
        )
        assert client.get("/api/reviews").json()[0]["title"] == "Shared server"
        assert client.get("/api/drafts/" + review_id).status_code == 404


def test_missing_frontend_build_keeps_api_and_mcp_available(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "frontend", tmp_path / "missing")
    with TestClient(server.app) as client:
        assert client.get("/").status_code == 503
        assert client.get("/api/reviews").json() == []
        response = client.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert len(response.json()["result"]["tools"]) == 5


@pytest.mark.asyncio
async def test_mcp_catalog_and_prompt():
    async with Client(server.mcp) as client:
        assert len(await client.list_tools()) == 5
        assert "review://guide" in {
            str(item.uri) for item in await client.list_resources()
        }
        assert "review_outline" in {item.name for item in await client.list_prompts()}
        resource = await client.read_resource("review://guide")
        assert "PRISMA" in resource[0].text
        prompt = await client.get_prompt("review_outline", {"question": "FastRP"})
        assert "FastRP" in prompt.messages[0].content.text


@pytest.mark.asyncio
async def test_search_knowledge_over_mcp(monkeypatch):
    monkeypatch.setattr(
        mcp_tools,
        "query_knowledge",
        lambda query: [
            {
                "id": "test-rule",
                "text": query,
                "source": "test",
                "section": "test-section",
            }
        ],
    )
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "search_knowledge", {"query": "Відтворюваність"}
        )

    assert result.structured_content["result"][0]["source"] == "test"


def test_knowledge_reuses_vectors_and_returns_sources(tmp_path):
    class Embeddings:
        def __init__(self):
            self.batches = []

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.batches.append(texts)
            return [[1.0, float(index + 1), 0.5] for index, _ in enumerate(texts)]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 1.0, 0.5]

    embeddings = Embeddings()
    first = search_knowledge("Відтворюваність", tmp_path, embeddings)
    second = search_knowledge("Цитування", tmp_path, embeddings)
    assert len(first) == len(second) == 3
    assert all(item.id and item.text and item.source and item.section for item in first)
    assert len(embeddings.batches) == 1
    assert len(embeddings.batches[0]) == len(GUIDE)


def test_site_publication_and_markdown_safety():
    import asyncio

    draft = asyncio.run(
        reviews.save_review(
            "<script>Title</script>",
            "# Огляд\n<script>alert(1)</script>\n[link](javascript:alert(1))",
        )
    )
    asyncio.run(reviews.publish_review(draft.review_id, True))
    with TestClient(server.app) as client:
        response = client.get("/api/reviews/" + draft.review_id)
        assert response.status_code == 200
        html = response.json()["html"]
        assert "<h1>Огляд</h1>" in html
        assert "<script>" not in html
        assert 'href="javascript:' not in html
        assert client.get("/reviews/" + "0" * 32).status_code == 404
        assert client.get("/reviews/bad.name").status_code == 404


@pytest.mark.asyncio
async def test_publication_url_and_edited_text(monkeypatch):
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    draft = await reviews.save_review("Edited", "old")
    result = await common.publish(
        draft.review_id, {"action": "edit", "content": "# New"}
    )
    assert json.loads(result).endswith("/reviews/" + draft.review_id)
    stored_review = reviews.get_review(draft.review_id, "published")
    assert stored_review is not None
    assert stored_review.content == "# New"
    with TestClient(server.app) as client:
        response = client.get("/api/reviews/" + draft.review_id)
        assert response.status_code == 200
        assert "<h1>New</h1>" in response.json()["html"]


@pytest.mark.asyncio
async def test_approval_publishes_saved_text_without_replacing_it(monkeypatch):
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    draft = await reviews.save_review("Original", "Точний текст чернетки")
    result = await common.publish(draft.review_id, True)
    assert json.loads(result).endswith("/reviews/" + draft.review_id)
    stored_review = reviews.get_review(draft.review_id, "published")
    assert stored_review is not None
    assert stored_review.content == draft.content


@pytest.mark.parametrize(
    "text",
    [
        "4242 4242 4242 4242",
        "UA123456789012345678901234567",
        "1234567890",
        "АА123456",
        "123456789",
        "+380501234567",
        "test@example.com",
    ],
)
def test_pii_types(text):
    assert text not in guardrails.redact_pii(text)
    assert guardrails.redact_pii("1910.03081v1") == "1910.03081v1"


def test_rate_limit_window_and_sessions(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(guardrails.time, "monotonic", lambda: now[0])
    limiter = guardrails.RateLimiter(2, 60)
    limiter.check("one")
    limiter.check("one")
    with pytest.raises(PermissionError):
        limiter.check("one")

    limiter.check("two")
    now[0] = 60
    limiter.check("one")


@pytest.mark.asyncio
async def test_planner_executor_replanner_cycle():
    decisions = iter(
        [
            ReplanDecision(
                action="replan",
                steps=["Перевір обмеження"],
                summary="Потрібне уточнення",
            ),
            ReplanDecision(action="finish", summary="Докази перевірено"),
        ]
    )
    executed = []

    class Model:
        def with_structured_output(self, schema):
            return RunnableLambda(
                lambda messages: (
                    Plan(steps=["Прочитай статтю"])
                    if schema is Plan
                    else next(decisions)
                )
            )

    async def execute(state):
        executed.append(state["messages"][-1][1])
        return {
            "messages": [*state["messages"], AIMessage(content="Результат перевірки")]
        }

    analysis = build_analysis(cast(BaseChatModel, Model()), RunnableLambda(execute))
    result = await analysis.ainvoke({"messages": [("user", "FastRP")]})
    assert len(executed) == 2
    assert "Перевір обмеження" in executed[1]
    assert result["messages"][-1].content == "Докази перевірено"


def test_replanner_only_requires_steps_for_replanning():
    assert ReplanDecision(
        action="continue", steps=["Не використовується"], summary="Далі"
    )
    with pytest.raises(ValueError):
        ReplanDecision(action="replan", steps=[], summary="Новий план")


@pytest.mark.asyncio
async def test_sqlite_resume_after_reopening(tmp_path, monkeypatch):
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
                            "args": {
                                "title": "Persistence",
                                "content": "Збережений огляд",
                            },
                            "id": "save",
                        }
                    ],
                ),
                AIMessage(content="Чернетку збережено"),
                AIMessage(content="Готово"),
            ]
        )
    )
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    database = str(tmp_path / "state.db")
    config: RunnableConfig = {"configurable": {"thread_id": "persistent"}}
    calls = []

    async def publish(review_id, approved):
        stored_review = reviews.get_review(review_id, "draft")
        assert stored_review is not None
        calls.append(stored_review.content)
        return "published"

    monkeypatch.setattr(main_langchain, "publish", publish)
    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        graph = main_langchain.build_graph(model, saver, planned=False)
        result = await graph.ainvoke({"messages": [("user", "FastRP")]}, config)
        assert result["__interrupt__"]
    # Нова connection і новий граф: LLM більше не має жодної відповіді.

    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        graph = main_langchain.build_graph(model, saver, planned=False)
        result = await graph.ainvoke(Command(resume=True), config)

    assert result["publication"] == "published"
    assert calls == ["Збережений огляд"]


def test_trajectory_contains_agent_and_redacts_pii(tmp_path):
    logger = TrajectoryLogger(tmp_path / "trajectory.json")
    logger.on_chat_model_start(
        {}, [], run_id="one", metadata={"agent_name": "research_agent"}
    )
    logger.on_llm_end(
        SimpleNamespace(
            generations=[
                [SimpleNamespace(message=AIMessage(content="mail@example.com"))]
            ]
        ),
        run_id="one",
    )
    step = json.loads(logger.path.read_text(encoding="utf-8"))[0]
    assert step["agent_name"] == "research_agent"
    assert step["output"] == ["[EMAIL]"]


@pytest.mark.asyncio
async def test_plain_answer_has_no_draft_or_approval():
    class Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = Model(
        messages=iter(
            [
                AIMessage(
                    content="Пояснення mail@example.com [файл](file:///C:/review.md)"
                )
            ]
        )
    )
    graph = main_langchain.build_graph(model, planned=False)
    result = await graph.ainvoke(
        {"messages": [("user", "Поясни термін")]},
        {"configurable": {"thread_id": "answer"}},
    )
    assert not result.get("__interrupt__")
    assert result["publication"] == ""
    assert result["content"] == "Пояснення [EMAIL] файл"
    from sqlalchemy import func, select

    from backend.database import reviews_table, transaction

    with transaction() as connection:
        count = connection.execute(
            select(func.count()).select_from(reviews_table)
        ).scalar_one()

    assert count == 0


def test_crewai_plain_answer_does_not_request_publication(monkeypatch, capsys):
    import main_crewai

    monkeypatch.setattr(
        main_crewai, "run_crew", lambda question: ("Звичайна відповідь", {}, None)
    )
    monkeypatch.setattr(main_crewai, "save_metrics", lambda *args: None)
    monkeypatch.setattr(
        main_crewai,
        "confirm_publication",
        lambda: pytest.fail("Підтвердження не потрібне"),
    )
    main_crewai.run_test("Поясни термін")
    assert "Звичайна відповідь" in capsys.readouterr().out
