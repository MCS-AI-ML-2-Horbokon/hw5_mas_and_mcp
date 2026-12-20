"""
Callbacks для журналювання кроків моделей та інструментів із ролями й токенами.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, Field

from domain import AgentRole
from guardrails import redact_pii

LLM_NODE = "llm"


class PendingStep(BaseModel):
    """
    Початок виклику та його місце у траєкторії.
    """

    started: float
    agent_name: str
    node_name: str


class TrajectoryStep(BaseModel):
    """
    Завершений крок; output зберігає довільний payload зовнішнього callback.
    """

    step_number: int
    agent_name: str
    node_name: str
    output: Any
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    timestamp: str
    duration_ms: int


class TrajectoryLogger(BaseCallbackHandler):
    """
    Адаптовано hw1_react_agent/logger.py для callbacks усіх агентів MAS.
    """

    run_inline = True

    def __init__(self, path: str | Path = "trajectory.json") -> None:
        self.path = Path(path)
        self.steps: list[TrajectoryStep] = []
        self.pending: dict[UUID, PendingStep] = {}
        self.usage: dict[str, int] = {}
        self.lock = Lock()

    def on_chat_model_start(
        self, serialized, messages, *, run_id, metadata=None, **kwargs
    ):
        metadata = metadata or {}
        node = metadata.get("langgraph_node", AgentRole.SUPERVISOR)
        agent = AgentRole.SUPERVISOR if node == "agent" else node
        self.pending[run_id] = PendingStep(
            started=monotonic(),
            agent_name=metadata.get("agent_name", agent),
            node_name=LLM_NODE,
        )

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kwargs):
        self.pending[run_id] = PendingStep(
            started=monotonic(),
            agent_name=(metadata or {}).get("agent_name", AgentRole.SUPERVISOR),
            node_name=serialized.get("name", "tool"),
        )

    def record(
        self,
        agent_name: str,
        node_name: str,
        output: Any,
        duration_ms: int = 0,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        """
        Додає типізований крок і зберігає знеособлений JSON журналу.
        """
        with self.lock:
            self.steps.append(
                TrajectoryStep(
                    step_number=len(self.steps) + 1,
                    agent_name=agent_name,
                    node_name=node_name,
                    output=output,
                    tool_calls=tool_calls or [],
                    timestamp=datetime.now(UTC).isoformat(),
                    duration_ms=duration_ms,
                )
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                redact_pii(
                    json.dumps(
                        [step.model_dump() for step in self.steps],
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                ),
                encoding="utf-8",
            )

    def finish(self, run_id: UUID, output: Any, tool_calls=None) -> None:
        """
        Завершує очікуваний виклик і обчислює його тривалість.
        """
        pending = self.pending.pop(
            run_id,
            PendingStep(started=monotonic(), agent_name="unknown", node_name="unknown"),
        )
        duration_ms = round((monotonic() - pending.started) * 1000)
        self.record(
            pending.agent_name, pending.node_name, output, duration_ms, tool_calls
        )

    def on_llm_end(self, response, *, run_id, **kwargs):
        messages = [
            generation.message for group in response.generations for generation in group
        ]
        for message in messages:
            for key, value in (getattr(message, "usage_metadata", None) or {}).items():
                if isinstance(value, int):
                    self.usage[key] = self.usage.get(key, 0) + value

        self.finish(
            run_id,
            [message.content for message in messages],
            [
                call
                for message in messages
                for call in getattr(message, "tool_calls", [])
            ],
        )

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.finish(run_id, str(output))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.finish(run_id, {"error": type(error).__name__})

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.finish(run_id, {"error": type(error).__name__})
