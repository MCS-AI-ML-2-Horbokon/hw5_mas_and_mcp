"""
Перевірки справжньої делегації LangGraph/CrewAI та інтеграції інструментів без платних LLM-викликів.
"""

from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

import common
from agents import langchain as main_langchain
from agents.crewai_tools import MCPTool
from backend import papers, reviews
from config import MODEL
from domain import ToolName
from guardrails import ALLOWLIST, SCHEMAS


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_graph_routing_and_hitl(monkeypatch, approved):
    publications = []

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    # Справжній supervisor виконує handoff, зокрема повторний пошук.

    roles = ["research_agent", "analysis_agent", "research_agent", "writer_agent"]
    messages = []
    for index, role in enumerate(roles):
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": f"transfer_to_{role}",
                            "args": {},
                            "id": f"handoff-{index}",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content=f"Результат {role}"),
            ]
        )
    # Writer справді зберігає документ; supervisor не підміняє його своєю редакцією.

    messages.insert(
        -1,
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "save_review",
                    "args": {
                        "title": "FastRP",
                        "content": "Фінальний огляд mail@example.com",
                    },
                    "id": "save",
                }
            ],
        ),
    )
    messages.append(AIMessage(content="Короткий підсумок від supervisor"))
    import server

    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    model = ScriptedModel(messages=iter(messages))

    async def publish(review_id, approved):
        if approved:
            stored_review = reviews.get_review(review_id, "draft")
            assert stored_review is not None
            publications.append(stored_review.content)

        return "published" if approved else "denied"

    monkeypatch.setattr(main_langchain, "publish", publish)
    graph = main_langchain.build_graph(model, planned=False)
    config: RunnableConfig = {"configurable": {"thread_id": "test"}}
    result = await graph.ainvoke({"messages": [("user", "FastRP")]}, config)
    handoffs = [
        call["name"]
        for message in result["messages"]
        for call in getattr(message, "tool_calls", [])
        if call["name"].startswith("transfer_to_")
    ]
    assert handoffs == [f"transfer_to_{role}" for role in roles]
    assert result["__interrupt__"]
    assert result["__interrupt__"][0].value["content"] == "Фінальний огляд [EMAIL]"
    assert not publications
    result = await graph.ainvoke(Command(resume=approved), config)
    assert bool(publications) == approved
    if approved:
        assert publications == ["Фінальний огляд [EMAIL]"]

    assert result["publication"] == ("published" if approved else "denied")
    model.messages = iter([AIMessage(content="Уточнення без нового рев’ю")])
    follow_up = await graph.ainvoke(
        {"messages": [("user", "Поясни один термін")]}, config
    )
    assert not follow_up.get("__interrupt__")
    assert follow_up["publication"] == ""
    assert follow_up["content"] == "Уточнення без нового рев’ю"
    assert len(publications) == int(approved)


@pytest.mark.asyncio
async def test_declined_publication_never_calls_mcp(monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("MCP не має викликатися після відмови")

    monkeypatch.setattr(common, "call_tool", forbidden)
    assert await common.publish("0" * 32, False) == "Публікацію відхилено"


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_returned_without_calling_mcp(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Некоректний виклик не має доходити до MCP")

    monkeypatch.setattr(common, "Client", forbidden)
    result = await common.call_tool(
        "analysis_agent",
        "get_paper_content",
        {"paper_ids": ["arxiv:1908.11512"]},
    )
    assert "error" in result


def test_crewai_wiring_without_paid_calls(monkeypatch):
    from crewai import Crew, Process
    from crewai.crews.crew_output import CrewOutput

    from agents import crewai as main_crewai

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")

    def tools(self, mcps):
        return [
            MCPTool(
                name=name,
                description="MCP",
                role_name=self.role,
                args_schema=SCHEMAS[name],
            )
            for name in ALLOWLIST[self.role]
        ]

    monkeypatch.setattr(main_crewai.ResearchAgent, "get_mcp_tools", tools)

    def kickoff(self):
        assert self.process == Process.hierarchical
        assert self.manager_agent.allow_delegation
        assert not self.manager_agent.tools
        assert len(self.tasks) == 1
        assert self.tasks[0].agent is None
        assert len(self.agents) == 3
        for agent in self.agents:
            assert agent.mcps
            assert {tool.name for tool in agent.tools} == ALLOWLIST[agent.role]
            assert not agent.allow_delegation

        return CrewOutput(raw="Огляд")

    monkeypatch.setattr(Crew, "kickoff", kickoff)
    content, usage, draft = main_crewai.run_crew("FastRP")
    assert draft is None
    assert content == "Огляд"
    assert not any(usage.values())


def test_crewai_manager_delegates_and_can_revisit_agents(monkeypatch):
    import json

    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    import server
    from agents import crewai as main_crewai

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    monkeypatch.setattr(
        main_crewai.ResearchAgent,
        "get_mcp_tools",
        lambda self, mcps: [
            MCPTool(
                name=name,
                description="MCP",
                role_name=self.role,
                args_schema=SCHEMAS[name],
            )
            for name in ALLOWLIST[self.role]
        ],
    )
    roles = ["research_agent", "analysis_agent", "research_agent", "writer_agent"]
    replies = []
    for index, role in enumerate(roles):
        arguments = json.dumps(
            {
                "coworker": role,
                "task": f"Перевір матеріали огляду, уточнення {index}",
                "context": "Питання: FastRP; джерело: 1908.11512v1",
            },
            ensure_ascii=False,
        )
        replies.extend(
            [
                (
                    "Thought: Delegate the next step.\nAction: Delegate work to coworker\n"
                    f"Action Input: {arguments}\nThought: Simulated next step.\n"
                    "Final Answer: This result must not replace actual delegation."
                ),
                f"Final Answer: Результат {role}",
            ]
        )
        if role == "writer_agent":
            replies.insert(
                -1,
                'Thought: Save the review.\nAction: save_review\nAction Input: {"title": "Review", "content": "Збережений огляд"}',
            )

    replies.append("Final Answer: Огляд mail@example.com")
    replies = iter(replies)
    prompts = []

    def completion(self, **kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        return ChatCompletion(
            id=f"test-{len(prompts)}",
            created=0,
            model=MODEL,
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": next(replies)},
                }
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    # Підміняємо тільки відповіді API: Crew та інструменти делегації справжні.

    monkeypatch.setattr(Completions, "create", completion)
    content, usage, draft = main_crewai.run_crew("FastRP")
    assert draft is not None
    assert draft.review_id
    stored_review = reviews.get_review(draft.review_id, "draft")
    assert stored_review is not None
    assert stored_review.content == "Збережений огляд"
    assert content == "Огляд [EMAIL]"
    assert usage["total_tokens"] == 15 * len(prompts)
    expected_roles = [role for worker in roles for role in ("manager", worker)]
    expected_roles.extend(["writer_agent", "manager"])
    assert len(prompts) == len(expected_roles)
    assert all(
        prompt.startswith(f"You are {role}.")
        for role, prompt in zip(expected_roles, prompts, strict=True)
    )


@pytest.mark.asyncio
async def test_langchain_tool_calls_real_mcp(monkeypatch):
    import server

    # MCP залишається справжнім, підміняється лише зовнішній arXiv API.
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def results(self, search):
            return iter(
                [
                    SimpleNamespace(
                        title="FastRP",
                        summary="Evidence",
                        get_short_id=lambda: "1910.03081v1",
                    )
                ]
            )

    monkeypatch.setattr(papers.arxiv, "Client", FakeClient)
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    tool = next(
        tool
        for tool in main_langchain.agent_tools("research_agent")
        if tool.name == "search_papers"
    )
    result = await tool.ainvoke({"query": "FastRP"})
    import json

    assert json.loads(result)[0]["paper_id"] == "1910.03081v1"


def test_crewai_tool_calls_real_mcp(monkeypatch, tmp_path):
    import server
    from agents.crewai_tools import MCPTool

    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    tool = MCPTool(
        name="save_review",
        description="MCP",
        role_name="writer_agent",
        args_schema=SCHEMAS[ToolName.SAVE_REVIEW],
    )
    with common.capture_review() as draft:
        tool.to_structured_tool().invoke(
            {
                "title": "Огляд",
                "content": "Огляд",
                "security_context": {"agent_fingerprint": {"id": "test"}},
            }
        )

    assert draft.review is not None
    assert draft.review.review_id
    stored_review = reviews.get_review(draft.review.review_id, "draft")
    assert stored_review is not None
    assert stored_review.content == "Огляд"
    assert draft.review.url.startswith("http://")
