import json
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.func import entrypoint, task
from pydantic import BaseModel, Field, model_validator

from config import MAX_EXECUTED_STEPS, MAX_PLAN_STEPS
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT


# Схеми й цикл адаптовано з hw2/schemas.py та hw3_library/planning.py.
class Plan(BaseModel):
    steps: list[str] = Field(min_length=1, max_length=MAX_PLAN_STEPS)


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"]
    steps: list[str] | None = Field(
        default=None,
        max_length=MAX_PLAN_STEPS,
        description="Нові кроки лише для replan; для continue/finish поле ігнорується",
    )
    summary: str

    @model_validator(mode="after")
    def check_steps(self):
        if self.action == "replan" and not self.steps:
            raise ValueError("Для replan потрібні непорожні нові кроки")
        return self


def build_analysis(model, executor):
    planner = model.with_structured_output(Plan)
    replanner = model.with_structured_output(ReplanDecision)

    @task
    async def make_plan(messages):
        return await planner.ainvoke([("system", PLANNER_PROMPT), *messages])

    @task
    async def execute(messages, step, results):
        return await executor.ainvoke(
            {
                "messages": [
                    *messages,
                    ("user", f"Поточний крок: {step}\nВиконано: {results}"),
                ]
            }
        )

    @task
    async def replan(remaining, results):
        return await replanner.ainvoke(
            [
                ("system", REPLANNER_PROMPT),
                (
                    "user",
                    json.dumps(
                        {"remaining": remaining, "results": results}, ensure_ascii=False
                    ),
                ),
            ]
        )

    @entrypoint(name="analysis_agent")
    async def analysis(state):
        messages = state["messages"]
        plan = await make_plan(messages)
        remaining, results, outputs = list(plan.steps), [], []
        summary = ""
        while remaining and len(results) < MAX_EXECUTED_STEPS:
            response = await execute(messages, remaining.pop(0), results)
            # Зберігаємо тільки нові повідомлення для історії й підрахунку токенів.
            outputs.extend(response["messages"][len(messages) + 1 :])
            results.append(str(response["messages"][-1].content))
            decision = await replan(remaining, results)
            summary = decision.summary
            if decision.action == "finish":
                break
            if decision.action == "replan":
                remaining = decision.steps
        return {
            "messages": [*outputs, AIMessage(content=summary, name="analysis_agent")]
        }

    analysis.name = "analysis_agent"
    return analysis.with_config(metadata={"agent_name": "analysis_agent"})
