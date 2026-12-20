"""
Консольний адаптер LangGraph-сервісу: введення, продовження сесії та підтвердження.
"""

import argparse
import asyncio

from agents.service import confirm_review, run_turn
from common import confirm_publication
from config import DEFAULT_QUESTION
from domain import Approval


async def run_test(question=None, thread_id=None, resume=False, pause=False):
    if not resume and question is None:
        question = DEFAULT_QUESTION

    result = await run_turn(question, thread_id=thread_id, resume=resume)
    if result.draft:
        print(result.draft.url)
        if not pause:
            print(result.draft.content)
            answer = await confirm_publication()
            decision = Approval.model_validate(answer)
            result = await confirm_review(decision, thread_id=result.thread_id)

    print(f"thread_id: {result.thread_id}")
    if result.draft:
        print(f"Стан збережено. Продовження: --thread-id {result.thread_id} --resume")
    else:
        print(result.publication or result.content)

    return result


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
