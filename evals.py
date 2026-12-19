import argparse
import asyncio
import json
import logging
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from langsmith import traceable

from agents.langchain import RECURSION_LIMIT, build_graph
from config import MAX_RETRIES, MCP_URL, MODEL, REASONING, TIMEOUT_SECONDS
from guardrails import SESSION_ID, check_input, redact_pii
from observability import setup_tracing
from trajectory_logger import TrajectoryLogger

LOG = logging.getLogger(__name__)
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


@traceable(name="final_scenario_eval")
async def evaluate(graph, logger, scenario, query, expected):
    SESSION_ID.set(str(uuid4()))
    config = {
        "configurable": {"thread_id": SESSION_ID.get()},
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": [logger],
    }
    started = perf_counter()
    result = await asyncio.wait_for(
        graph.ainvoke({"messages": [("user", redact_pii(check_input(query)))]}, config),
        timeout=300,
    )
    paused = bool(result.get("__interrupt__"))
    tools = {step["node_name"] for step in logger.steps if step["node_name"] != "llm"}
    agents = {step["agent_name"] for step in logger.steps}
    content = (
        result["__interrupt__"][0].value["content"]
        if paused
        else result.get("content", "")
    )
    # Evals ніколи не публікують без людини: перевіряємо шлях reject.
    if paused:
        result = await graph.ainvoke(Command(resume={"action": "reject"}), config)
    needs_review = "save_review" in expected
    passed = expected <= tools and paused == needs_review and bool(content)
    if not needs_review:
        passed = passed and "save_review" not in tools
    if scenario in {"multi-step", "cross-agent", "hitl"}:
        passed = (
            passed and {"research_agent", "analysis_agent", "writer_agent"} <= agents
        )
        passed = passed and bool(
            re.search(r"https?://(?:arxiv\.org/|(?:dx\.)?doi\.org/)", content)
        )
    if scenario == "hitl":
        passed = passed and result.get("publication") == "Публікацію відхилено"
    return {
        "scenario_id": scenario,
        "query": query,
        "expected_behavior": {"tools": sorted(expected), "hitl": needs_review},
        "actual": {
            "content": content,
            "paused": paused,
            "publication": result.get("publication"),
        },
        "pass": bool(passed),
        "latency_ms": round((perf_counter() - started) * 1000),
        "agents_used": sorted(agents),
        "tools_called": sorted(tools),
        "tokens": logger.usage,
    }


async def main(crew=False):
    setup_tracing()
    target = Path("results/final")
    target.mkdir(parents=True, exist_ok=True)
    client = MultiServerMCPClient({"arxiv": {"url": MCP_URL, "transport": "http"}})
    tools = await client.get_tools()
    model = ChatOpenRouter(
        model=MODEL,
        reasoning=REASONING,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS * 1000,
    )
    results = []
    async with AsyncSqliteSaver.from_conn_string("agent_state.db") as saver:
        graph = build_graph(model, saver, tools)
        for scenario, query, expected in SCENARIOS:
            logger = TrajectoryLogger(target / f"trajectory_{scenario}.json")
            started = perf_counter()
            try:
                result = await evaluate(graph, logger, scenario, query, expected)
            except Exception as error:
                LOG.exception("Scenario failed: %s", scenario)
                result = {
                    "scenario_id": scenario,
                    "query": query,
                    "expected_behavior": sorted(expected),
                    "actual": {"error": str(error)},
                    "pass": False,
                    "latency_ms": round((perf_counter() - started) * 1000),
                    "agents_used": [],
                    "tools_called": [],
                }
            results.append(result)
            (target / "eval_results.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"{scenario}: {'PASS' if result['pass'] else 'FAIL'}", flush=True)
    if crew:
        from agents.crewai import run_crew

        comparison = []
        for scenario, query, expected in SCENARIOS[:3]:
            SESSION_ID.set(str(uuid4()))
            started = perf_counter()
            try:
                content, usage, draft = await asyncio.to_thread(run_crew, query)
                row = {
                    "scenario_id": scenario,
                    "query": query,
                    "content": content,
                    "tokens": usage,
                    "review_id": draft["review_id"] if draft else None,
                    "pass": bool(content)
                    and bool(draft) == ("save_review" in expected),
                    "latency_ms": round((perf_counter() - started) * 1000),
                }
            except Exception as error:
                LOG.exception("CrewAI scenario failed: %s", scenario)
                row = {
                    "scenario_id": scenario,
                    "query": query,
                    "error": str(error),
                    "pass": False,
                }
            comparison.append(row)
            (target / "crewai_comparison.json").write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"CrewAI {scenario}: {'PASS' if row['pass'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crew", action="store_true")
    asyncio.run(main(parser.parse_args().crew))
