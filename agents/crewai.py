import os

from crewai import LLM, Agent, Crew, Process, Task
from crewai.mcp import MCPServerHTTP, create_static_tool_filter
from langsmith import traceable
from langsmith.wrappers import wrap_openai

from agents.crewai_tools import ResearchAgent
from common import capture_review
from config import BASE_URL, MAX_RETRIES, MCP_URL, MODEL, REASONING, TIMEOUT_SECONDS
from guardrails import ALLOWLIST, redact_pii, sanitize_output
from prompts import MANAGER_PROMPT, ROLES, SAFETY

PROVIDER = "openai"
MAX_ITER = 6
MANAGER_MAX_ITER = 12
STOP_WORDS = ["\nObservation:", "\nThought:"]


@traceable(name="crewai_task")
def task_completed(output):
    return {"agent": output.agent, "output": redact_pii(output.raw)}


@traceable(name="crewai_review")
def run_crew(question: str):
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
        role="manager",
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
    # Усі агенти використовують одну LLM, тому враховуємо її usage лише раз.
    usage = llm.get_token_usage_summary().model_dump()
    return sanitize_output(result.raw), usage, draft or None
