import argparse
import asyncio
from time import perf_counter
from uuid import uuid4

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agents.langchain import RECURSION_LIMIT, build_graph
from common import confirm_publication
from config import (
    DEFAULT_QUESTION,
    MAX_RETRIES,
    MCP_URL,
    MODEL,
    REASONING,
    STATE_DB,
    TIMEOUT_SECONDS,
)
from guardrails import SESSION_ID, check_input, redact_pii
from observability import save_metrics, setup_tracing
from trajectory_logger import TrajectoryLogger


async def run_test(
    question=None,
    thread_id=None,
    resume=False,
    pause=False,
    approval=None,
    progress=None,
):
    if not resume and question is None:
        question = DEFAULT_QUESTION
    if question is not None:
        question = redact_pii(check_input(question))
    setup_tracing()
    model = ChatOpenRouter(
        model=MODEL,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS * 1000,  # ty:ignore[unknown-argument]
        reasoning=REASONING,
    )
    client = MultiServerMCPClient({"arxiv": {"url": MCP_URL, "transport": "http"}})
    tools = await client.get_tools()
    logger = TrajectoryLogger()
    started = perf_counter()
    async with AsyncSqliteSaver.from_conn_string(str(STATE_DB)) as saver:
        if resume and thread_id is None:
            checkpoints = [
                checkpoint async for checkpoint in saver.alist(None, limit=1)
            ]
            if not checkpoints:
                raise ValueError("Немає збережених сесій для --resume")
            thread_id = checkpoints[0].config["configurable"]["thread_id"]
        thread_id = thread_id or str(uuid4())
        SESSION_ID.set(thread_id)
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
            "callbacks": [logger, progress] if progress else [logger],
        }
        app = build_graph(model, saver, tools)
        snapshot = await app.aget_state(config)
        if resume and not snapshot.values:
            raise ValueError("Для thread_id немає збереженого стану")
        if not resume and snapshot.values:
            raise ValueError("thread_id вже існує; використайте --resume або новий ID")
        if approval is not None and not snapshot.interrupts:
            raise ValueError("Немає чернетки, що очікує підтвердження")
        if resume and pause and question is not None and snapshot.interrupts:
            await app.ainvoke(Command(resume={"action": "reject"}), config)
            snapshot = await app.aget_state(config)
        if resume:
            if snapshot.next and question is not None:
                raise ValueError(
                    "Є незавершене виконання; спочатку використайте --resume без нового повідомлення"
                )
            if not snapshot.next and question is None:
                raise ValueError(
                    "Виконання завершено; передайте нове повідомлення разом із --resume"
                )
            request = (
                {"messages": [("user", question)]} if question is not None else None
            )
        else:
            template = await client.get_prompt(
                "arxiv", "review_outline", arguments={"question": question}
            )
            request = {"messages": template}
        response = await app.ainvoke(request, config)
        if logger.usage:
            save_metrics("langgraph", started, logger.usage)
        if response.get("__interrupt__"):
            print(response["__interrupt__"][0].value["url"])
        if response.get("__interrupt__") and (approval is not None or not pause):
            print(response["__interrupt__"][0].value["content"])
            approved = approval if approval is not None else await confirm_publication()
            response = await app.ainvoke(Command(resume=approved), config)
        print(f"thread_id: {thread_id}")
        if response.get("__interrupt__"):
            print("Стан збережено. Продовження: --thread-id " + thread_id + " --resume")
    if not response.get("__interrupt__"):
        print(response.get("publication") or response.get("content", ""))
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--thread-id")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Продовжити останню сесію або вказаний --thread-id",
    )
    parser.add_argument("--pause", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_test(args.question, args.thread_id, args.resume, args.pause))
