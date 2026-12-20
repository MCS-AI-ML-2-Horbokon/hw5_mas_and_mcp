"""
Побудова LangGraph-команди із supervisor, спеціалістами та HITL-паузою публікації.
"""

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from langgraph_supervisor import create_supervisor
from pydantic import JsonValue

from agents.planning import build_analysis
from common import call_tool, publish, saved_review
from domain import AgentRole, Approval, ApprovalAction, ToolName
from guardrails import ALLOWLIST, SCHEMAS, sanitize_output
from prompts import ROLES, SAFETY, SUPERVISOR_PROMPT

RECURSION_LIMIT = 50


class ReviewState(MessagesState):
    content: str
    publication: str


def _guarded_tool(
    role: AgentRole, name: ToolName, original: BaseTool | None
) -> StructuredTool:
    """
    Обгортає один MCP-інструмент перевіркою ролі та аргументів.
    """
    executor = original.ainvoke if original else None
    description = original.description if original else f"MCP: {name}"

    async def invoke(**kwargs: JsonValue) -> str:
        """
        Передає виклик адаптеру MCP через спільний executor.
        """
        return await call_tool(role, name, kwargs, invoke=executor)

    return StructuredTool.from_function(
        coroutine=invoke,
        name=name,
        description=description,
        args_schema=SCHEMAS[name],
    )


def agent_tools(
    role: AgentRole | str,
    mcp_tools: list[BaseTool] | None = None,
) -> list[StructuredTool]:
    """
    Будує лише дозволені інструменти ролі зі спільною runtime-перевіркою.
    """
    role = AgentRole(role)
    available = {tool.name: tool for tool in mcp_tools or []}
    return [
        _guarded_tool(role, name, available.get(name))
        for name in sorted(ALLOWLIST[role])
    ]


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    mcp_tools: list[BaseTool] | None = None,
    planned: bool = True,
) -> CompiledStateGraph:
    """
    Поєднує supervisor і спеціалістів з окремою контрольованою паузою публікації.
    """
    agents = []
    for role, prompt in ROLES.items():
        agent = create_agent(
            model=model,
            tools=agent_tools(role, mcp_tools),
            name=role,
            system_prompt=prompt + SAFETY,
        ).with_config(metadata={"agent_name": role})
        if role == AgentRole.ANALYST and planned:
            agent = build_analysis(model, agent)

        agents.append(agent)

    supervisor = create_supervisor(
        agents=agents,
        model=model,
        prompt=SUPERVISOR_PROMPT + SAFETY,
        output_mode="full_history",
    )

    async def approval(state: ReviewState) -> dict[str, str]:
        """
        Зупиняє граф лише для фактично збереженої чернетки поточного ходу.
        """
        content = sanitize_output(str(state["messages"][-1].content))
        draft = saved_review(state["messages"])

        if draft is None:
            return {"content": content, "publication": ""}

        raw_decision = interrupt(
            {"action": ToolName.PUBLISH_REVIEW, **draft.model_dump(mode="json")}
        )

        if isinstance(raw_decision, bool):
            decision = raw_decision
        else:
            decision = Approval.model_validate(raw_decision)

        content = draft.content

        if isinstance(decision, Approval) and decision.action == ApprovalAction.EDIT:
            content = sanitize_output(decision.content or draft.content)

        return {
            "content": content,
            "publication": await publish(draft.review_id, decision),
        }

    graph = StateGraph(ReviewState)  # ty: ignore[invalid-argument-type]
    graph.add_node("review", supervisor.compile())
    graph.add_node("approval", approval)
    graph.add_edge(START, "review")
    graph.add_edge("review", "approval")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
