"""
Дослідницька команда CrewAI з hierarchical manager і трьома спеціалістами.
"""

import os

from crewai import LLM, Agent, Crew, Process, Task
from crewai.crews.crew_output import CrewOutput
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.mcp import MCPServerHTTP, create_static_tool_filter
from langsmith.wrappers import wrap_openai

from agents.crewai_tools import ResearchAgent
from common import capture_review
from config import BASE_URL, MAX_RETRIES, MCP_URL, MODEL, REASONING, TIMEOUT_SECONDS
from domain import AgentRole, SavedReview
from guardrails import ALLOWLIST, redact_pii, sanitize_output
from observability import traced
from prompts import MANAGER_PROMPT, ROLES, SAFETY

PROVIDER = "openai"
MAX_ITER = 6
MANAGER_MAX_ITER = 12
STOP_WORDS = ["\nObservation:", "\nThought:"]


@traced(name="crewai_task")
def task_completed(output):
    return {"agent": output.agent, "output": redact_pii(output.raw)}


@traced(name="crewai_review")
def run_crew(question: str) -> tuple[str, dict[str, int], SavedReview | None]:
    """
    Виконує делеговану задачу та повертає текст, usage і фактично збережений документ.
    """
    llm = LLM(
        model=MODEL,
        provider=PROVIDER,
        base_url=BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS,
        stop=STOP_WORDS,
        extra_body={"reasoning": REASONING},
    )
    # LLM — фабрика: provider=openai повертає саме native OpenAICompletion.
    assert isinstance(llm, OpenAICompletion)
    llm.client = wrap_openai(llm.client)
    agents = []
    for role, prompt in ROLES.items():
        agent = ResearchAgent(
            role=role,
            goal=prompt,
            backstory=prompt + SAFETY,
            llm=llm,
            mcps=[
                MCPServerHTTP(
                    url=MCP_URL,
                    tool_filter=create_static_tool_filter(
                        allowed_tool_names=sorted(ALLOWLIST[role])
                    ),
                )
            ],
            allow_delegation=False,
            max_iter=MAX_ITER,
        )
        # Hierarchical delegation не виконує автоматичне завантаження mcps виконавців.
        agent.tools = agent.get_mcp_tools(agent.mcps)
        if {tool.name for tool in agent.tools} != ALLOWLIST[role]:
            raise RuntimeError(f"Не завантажено MCP-tools для {role}")

        agents.append(agent)

    manager = Agent(
        role=AgentRole.MANAGER,
        goal=MANAGER_PROMPT,
        backstory="Керуєш командою дослідників і перевіряєш їхні результати." + SAFETY,
        llm=llm,
        allow_delegation=True,
        max_iter=MANAGER_MAX_ITER,
    )
    crew = Crew(
        agents=agents,
        tasks=[
            Task(
                description=f"Виконай запит користувача: {question}",
                expected_output="Відповідь українською відповідно до запиту. Лише для явно запитаного рев'ю — збережена чернетка з вебпосиланням.",
            ),
        ],
        manager_agent=manager,
        process=Process.hierarchical,
        task_callback=task_completed,
        verbose=False,
        tracing=False,
    )
    with capture_review() as draft:
        result = crew.kickoff()

    assert isinstance(result, CrewOutput)

    # Усі агенти використовують одну LLM, тому враховуємо її usage лише раз.
    usage = llm.get_token_usage_summary().model_dump()
    return sanitize_output(result.raw), usage, draft.review
