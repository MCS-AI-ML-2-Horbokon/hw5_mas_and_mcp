from langchain.agents import create_agent
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from langgraph_supervisor import create_supervisor

from agents.planning import build_analysis
from common import call_tool, publish, saved_review
from guardrails import ALLOWLIST, SCHEMAS, sanitize_output
from prompts import ROLES, SAFETY, SUPERVISOR_PROMPT

RECURSION_LIMIT = 50


class ReviewState(MessagesState):
    content: str
    publication: str


def agent_tools(role: str, mcp_tools=None):
    tools = []
    available = {tool.name: tool for tool in mcp_tools or []}
    for name in sorted(ALLOWLIST[role]):

        async def invoke(_name=name, **kwargs):
            original = available.get(_name)
            return await call_tool(
                role,
                _name,
                kwargs,
                invoke=original.ainvoke if original else None,
            )

        tools.append(
            StructuredTool.from_function(
                coroutine=invoke,
                name=name,
                description=available[name].description
                if name in available
                else f"MCP: {name}",
                args_schema=SCHEMAS[name],
            )
        )
    return tools


def build_graph(model, checkpointer=None, mcp_tools=None, planned=True):
    agents = []
    for role, prompt in ROLES.items():
        agent = create_agent(
            model=model,
            tools=agent_tools(role, mcp_tools),
            name=role,
            system_prompt=prompt + SAFETY,
        ).with_config(metadata={"agent_name": role})
        if role == "analysis_agent" and planned:
            agent = build_analysis(model, agent)
        agents.append(agent)
    supervisor = create_supervisor(
        agents=agents,
        model=model,
        prompt=SUPERVISOR_PROMPT + SAFETY,
        output_mode="full_history",
    )

    async def approval(state):
        content = sanitize_output(str(state["messages"][-1].content))
        draft = saved_review(state["messages"])
        if draft is None:
            return {"content": content, "publication": ""}
        approved = interrupt({"action": "publish_review", **draft})
        if isinstance(approved, dict) and approved.get("action") == "edit":
            content = sanitize_output(approved.get("content") or draft["content"])
        else:
            content = draft["content"]
        return {
            "content": content,
            "publication": await publish(draft["review_id"], approved),
        }

    graph = StateGraph(ReviewState)
    graph.add_node("review", supervisor.compile())
    graph.add_node("approval", approval)
    graph.add_edge(START, "review")
    graph.add_edge("review", "approval")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
