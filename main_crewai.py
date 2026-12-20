"""
Консольний запуск CrewAI та інтерактивне підтвердження публікації рев’ю.
"""

import argparse
import asyncio
from time import perf_counter
from uuid import uuid4

from agents.crewai import run_crew
from common import confirm_publication, publish
from config import DEFAULT_QUESTION
from guardrails import SESSION_ID, check_input, redact_pii
from observability import save_metrics, setup_tracing


def run_test(question=DEFAULT_QUESTION):
    SESSION_ID.set(str(uuid4()))
    question = redact_pii(check_input(question))
    setup_tracing()
    started = perf_counter()
    content, usage, draft = run_crew(question)
    save_metrics("crewai", started, usage)
    if draft is None:
        print(content)
    else:
        print(draft.content)
        print(draft.url)
        approved = asyncio.run(confirm_publication())
        print(asyncio.run(publish(draft.review_id, approved)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    run_test(parser.parse_args().question)
