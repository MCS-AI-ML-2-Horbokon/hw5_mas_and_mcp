import json
import os
import sys
from pathlib import Path
from time import perf_counter

from config import MODEL


def setup_tracing():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    os.environ.setdefault("LANGSMITH_PROJECT", "homework-4")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    os.environ.setdefault(
        "LANGSMITH_TRACING", "true" if os.environ.get("LANGSMITH_API_KEY") else "false"
    )


def save_metrics(framework: str, started: float, usage: dict):
    target = Path("results")
    target.mkdir(exist_ok=True)
    metrics = {
        "framework": framework,
        "model": MODEL,
        "seconds": round(perf_counter() - started, 3),
        "tokens": usage,
    }
    (target / f"{framework}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
