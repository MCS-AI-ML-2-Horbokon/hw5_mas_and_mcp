import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import monotonic

from langchain_core.callbacks import BaseCallbackHandler

from guardrails import redact_pii


class TrajectoryLogger(BaseCallbackHandler):
    """Адаптовано hw1_react_agent/logger.py для callbacks усіх агентів MAS."""

    run_inline = True

    def __init__(self, path="trajectory.json"):
        self.path = Path(path)
        self.steps = []
        self.pending = {}
        self.usage = {}
        self.lock = Lock()

    def on_chat_model_start(
        self, serialized, messages, *, run_id, metadata=None, **kwargs
    ):
        metadata = metadata or {}
        node = metadata.get("langgraph_node", "supervisor")
        self.pending[run_id] = (
            monotonic(),
            metadata.get("agent_name", "supervisor" if node == "agent" else node),
            "llm",
        )

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kwargs):
        self.pending[run_id] = (
            monotonic(),
            (metadata or {}).get("agent_name", "supervisor"),
            serialized.get("name", "tool"),
        )

    def record(self, agent_name, node_name, output, duration_ms=0, tool_calls=None):
        with self.lock:
            self.steps.append(
                {
                    "step_number": len(self.steps) + 1,
                    "agent_name": agent_name,
                    "node_name": node_name,
                    "output": output,
                    "tool_calls": tool_calls or [],
                    "timestamp": datetime.now(UTC).isoformat(),
                    "duration_ms": duration_ms,
                }
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                redact_pii(
                    json.dumps(self.steps, ensure_ascii=False, indent=2, default=str)
                ),
                encoding="utf-8",
            )

    def finish(self, run_id, output, tool_calls=None):
        started, agent, node = self.pending.pop(
            run_id, (monotonic(), "unknown", "unknown")
        )
        self.record(
            agent, node, output, round((monotonic() - started) * 1000), tool_calls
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
