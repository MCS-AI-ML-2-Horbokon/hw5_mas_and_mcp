"""
Налаштування LangSmith та збереження метрик часу й використання токенів.
"""

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, cast

from langsmith import traceable

from config import MODEL


def traced[F: Callable[..., Any]](*, name: str, run_type: Literal["chain", "tool"] = "chain") -> Callable[[F], F]:
    """
    Зберігає сигнатуру функції: тип traceable з langsmith_extra некоректний для ty.
    """

    def decorate(function: F) -> F:
        """
        Застосовує стандартний LangSmith-декоратор без зміни runtime-поведінки.
        """
        return cast(F, traceable(name=name, run_type=run_type)(function))  # ty:ignore[invalid-return-type]

    return decorate


def setup_tracing() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")

    os.environ.setdefault("LANGSMITH_PROJECT", "homework-4")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    os.environ.setdefault(
        "LANGSMITH_TRACING", "true" if os.environ.get("LANGSMITH_API_KEY") else "false"
    )


def save_metrics(framework: str, started: float, usage: dict[str, int]) -> None:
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
