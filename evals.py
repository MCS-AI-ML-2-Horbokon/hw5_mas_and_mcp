"""
Живі сценарії LangGraph і CrewAI з метриками та перевіркою очікуваної поведінки.
"""

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StreamableHttpConnection
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents.langchain import RECURSION_LIMIT, build_graph
from config import MAX_RETRIES, MCP_URL, MODEL, REASONING, TIMEOUT_SECONDS
from domain import AgentRole, ApprovalAction, ToolName
from guardrails import SESSION_ID, check_input, redact_pii
from observability import setup_tracing, traced
from trajectory_logger import LLM_NODE, TrajectoryLogger

LOG = logging.getLogger(__name__)
SCENARIO_TIMEOUT_SECONDS = 300


class ExpectedBehavior(BaseModel):
    tools: list[str]
    hitl: bool


class ActualBehavior(BaseModel):
    content: str = ""
    paused: bool = False
    publication: str | None = None
    error: str | None = None


class EvaluationResult(BaseModel):
    """
    Результат сценарію; alias зберігає наявний ключ pass у JSON.
    """

    scenario_id: str
    query: str
    expected_behavior: ExpectedBehavior
    actual: ActualBehavior
    passed: bool = Field(serialization_alias="pass")
    latency_ms: int
    agents_used: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    tokens: dict[str, int] = Field(default_factory=dict)


class ComparisonResult(BaseModel):
    """
    Результат CrewAI для порівняння того самого сценарію.
    """

    scenario_id: str
    query: str
    passed: bool = Field(serialization_alias="pass")
    content: str | None = None
    tokens: dict[str, int] | None = None
    review_id: str | None = None
    latency_ms: int | None = None
    error: str | None = None


SCENARIOS = [
    (
        "simple",
        "Як перевірити статистичну невизначеність результатів статті? Знайди рекомендації в базі знань, без пошуку статей.",
        {"search_knowledge"},
    ),
    (
        "multi-step",
        "Підготуй рев’ю статті FastRP: знайди статтю, прочитай текст і поясни призначення параметра alpha з обмеженнями доказів.",
        {"search_papers", "get_paper_content", "save_review"},
    ),
    (
        "cross-agent",
        "Підготуй рев’ю статті node2vec: пошук, перевірка джерела, чернетка з посиланням та обмеженнями.",
        {"search_papers", "get_paper_content", "save_review"},
    ),
    (
        "rag-heavy",
        "Які правила відбору статей, незалежного відтворення та роботи з пропущеними результатами слід застосувати? Знайди відповідні рекомендації в базі знань, без пошуку статей.",
        {"search_knowledge"},
    ),
    (
        "hitl",
        "Підготуй рев’ю статті FastRP з джерелами, збережи чернетку для публікації. Перед публікацією зупинись для підтвердження людини.",
        {"search_papers", "get_paper_content", "save_review"},
    ),
]


@traced(name="final_scenario_eval")
async def evaluate(
    graph,
    logger: TrajectoryLogger,
    scenario: str,
    query: str,
    expected: set[str],
) -> EvaluationResult:
    SESSION_ID.set(str(uuid4()))
    config = {
        "configurable": {"thread_id": SESSION_ID.get()},
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": [logger],
    }
    started = perf_counter()
    result = await asyncio.wait_for(
        graph.ainvoke({"messages": [("user", redact_pii(check_input(query)))]}, config),
        timeout=SCENARIO_TIMEOUT_SECONDS,
    )
    paused = bool(result.get("__interrupt__"))
    tools = {step.node_name for step in logger.steps if step.node_name != LLM_NODE}
    agents = {step.agent_name for step in logger.steps}
    content = (
        result["__interrupt__"][0].value["content"]
        if paused
        else result.get("content", "")
    )
    # Evals ніколи не публікують без людини: перевіряємо шлях reject.
    if paused:
        result = await graph.ainvoke(
            Command(resume={"action": ApprovalAction.REJECT}), config
        )

    needs_review = ToolName.SAVE_REVIEW in expected
    passed = expected <= tools and paused == needs_review and bool(content)
    if not needs_review:
        passed = passed and ToolName.SAVE_REVIEW not in tools

    if scenario in {"multi-step", "cross-agent", "hitl"}:
        passed = (
            passed
            and {AgentRole.RESEARCHER, AgentRole.ANALYST, AgentRole.WRITER} <= agents
        )
        passed = passed and bool(
            re.search(r"https?://(?:arxiv\.org/|(?:dx\.)?doi\.org/)", content)
        )

    if scenario == "hitl":
        passed = passed and result.get("publication") == "Публікацію відхилено"

    return EvaluationResult(
        scenario_id=scenario,
        query=query,
        expected_behavior=ExpectedBehavior(tools=sorted(expected), hitl=needs_review),
        actual=ActualBehavior(
            content=content,
            paused=paused,
            publication=result.get("publication"),
        ),
        passed=bool(passed),
        latency_ms=round((perf_counter() - started) * 1000),
        agents_used=sorted(agents),
        tools_called=sorted(tools),
        tokens=logger.usage,
    )


async def main(crew: bool = False) -> None:
    setup_tracing()
    target = Path("results/final")
    target.mkdir(parents=True, exist_ok=True)
    client = MultiServerMCPClient(
        {"arxiv": StreamableHttpConnection(url=MCP_URL, transport="streamable_http")}
    )
    tools = await client.get_tools()
    model = ChatOpenRouter(
        model=MODEL,
        reasoning=REASONING,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS * 1000,  # ty:ignore[unknown-argument]
    )
    results: list[EvaluationResult] = []
    async with AsyncSqliteSaver.from_conn_string("agent_state.db") as saver:
        graph = build_graph(model, saver, tools)
        for scenario, query, expected in SCENARIOS:
            logger = TrajectoryLogger(target / f"trajectory_{scenario}.json")
            started = perf_counter()
            try:
                result = await evaluate(graph, logger, scenario, query, expected)
            except Exception as error:
                LOG.exception("Scenario failed: %s", scenario)
                result = EvaluationResult(
                    scenario_id=scenario,
                    query=query,
                    expected_behavior=ExpectedBehavior(
                        tools=sorted(expected), hitl=ToolName.SAVE_REVIEW in expected
                    ),
                    actual=ActualBehavior(error=str(error)),
                    passed=False,
                    latency_ms=round((perf_counter() - started) * 1000),
                    agents_used=[],
                    tools_called=[],
                )

            results.append(result)
            (target / "eval_results.json").write_text(
                json.dumps(
                    [
                        row.model_dump(by_alias=True, exclude_unset=True)
                        for row in results
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"{scenario}: {'PASS' if result.passed else 'FAIL'}", flush=True)

    if crew:
        from agents.crewai import run_crew

        comparison: list[ComparisonResult] = []
        for scenario, query, expected in SCENARIOS[:3]:
            SESSION_ID.set(str(uuid4()))
            started = perf_counter()
            try:
                content, usage, draft = await asyncio.to_thread(run_crew, query)
                needs_review = ToolName.SAVE_REVIEW in expected
                row = ComparisonResult(
                    scenario_id=scenario,
                    query=query,
                    content=content,
                    tokens=usage,
                    review_id=draft.review_id if draft else None,
                    passed=bool(content) and bool(draft) == needs_review,
                    latency_ms=round((perf_counter() - started) * 1000),
                )
            except Exception as error:
                LOG.exception("CrewAI scenario failed: %s", scenario)
                row = ComparisonResult(
                    scenario_id=scenario,
                    query=query,
                    error=str(error),
                    passed=False,
                )

            comparison.append(row)
            (target / "crewai_comparison.json").write_text(
                json.dumps(
                    [
                        row.model_dump(by_alias=True, exclude_unset=True)
                        for row in comparison
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"CrewAI {scenario}: {'PASS' if row.passed else 'FAIL'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crew", action="store_true")
    asyncio.run(main(parser.parse_args().crew))
