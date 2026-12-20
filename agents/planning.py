"""
Вкладений цикл планування, виконання та перепланування аналізу джерел.
"""

import json
from collections.abc import Sequence
from typing import Self, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage
from langchain_core.runnables import Runnable
from langgraph.func import entrypoint, task
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field, model_validator

from config import MAX_EXECUTED_STEPS, MAX_PLAN_STEPS
from domain import AgentRole, PlanAction
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT


class Plan(BaseModel):
    steps: list[str] = Field(min_length=1, max_length=MAX_PLAN_STEPS)


class ReplanDecision(BaseModel):
    action: PlanAction
    steps: list[str] | None = Field(
        default=None,
        max_length=MAX_PLAN_STEPS,
        description="Нові кроки лише для replan; для continue/finish поле ігнорується",
    )
    summary: str

    @model_validator(mode="after")
    def check_steps(self) -> Self:
        """
        Для перепланування потрібні кроки; зайві steps для інших дій не заважають.
        """
        if self.action == PlanAction.REPLAN and not self.steps:
            raise ValueError("Для replan потрібні непорожні нові кроки")

        return self


def build_analysis(model: BaseChatModel, executor: Runnable) -> Runnable:
    """
    Вбудовує обмежений цикл планування та перевірки результатів у агента-аналітика.
    """
    planner = model.with_structured_output(Plan)
    replanner = model.with_structured_output(ReplanDecision)

    @task
    async def make_plan(messages: Sequence[BaseMessage]) -> Plan:
        """
        Створює початковий план на основі отриманого контексту.
        """
        result = await planner.ainvoke([("system", PLANNER_PROMPT), *messages])
        return Plan.model_validate(result)

    @task
    async def execute(
        messages: Sequence[BaseMessage], step: str, results: list[str]
    ) -> MessagesState:
        """
        Передає виконавцю один крок та вже зібрані докази.
        """
        response = await executor.ainvoke(
            {
                "messages": [
                    *messages,
                    ("user", f"Поточний крок: {step}\nВиконано: {results}"),
                ]
            }
        )
        return cast(MessagesState, response)

    @task
    async def replan(remaining: list[str], results: list[str]) -> ReplanDecision:
        """
        Вирішує, чи достатньо доказів або решту плану потрібно змінити.
        """
        result = await replanner.ainvoke(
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
        return ReplanDecision.model_validate(result)

    @entrypoint(name=AgentRole.ANALYST)
    async def analysis(state: MessagesState) -> MessagesState:
        """
        Зберігає лише нові повідомлення виконавця та підсумок перевірки плану.
        """
        messages = state["messages"]
        plan = await make_plan(messages)
        remaining = list(plan.steps)
        results: list[str] = []
        outputs: list[AnyMessage] = []
        summary = ""

        while remaining and len(results) < MAX_EXECUTED_STEPS:
            step = remaining.pop(0)
            response = await execute(messages, step, results)
            # Зберігаємо тільки нові повідомлення для історії й підрахунку токенів.
            context_size = len(messages) + 1
            new_messages = response["messages"][context_size:]
            outputs.extend(new_messages)

            last_message = response["messages"][-1]
            results.append(str(last_message.content))

            decision = await replan(remaining, results)
            summary = decision.summary

            if decision.action == PlanAction.FINISH:
                break

            if decision.action == PlanAction.REPLAN:
                assert decision.steps is not None
                remaining = decision.steps

        return {
            "messages": [*outputs, AIMessage(content=summary, name=AgentRole.ANALYST)]
        }

    analysis.name = AgentRole.ANALYST
    return analysis.with_config(metadata={"agent_name": AgentRole.ANALYST})
