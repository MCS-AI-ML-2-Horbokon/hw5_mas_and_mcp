"""
Перетворення callbacks LangGraph на короткі події для інтерфейсу.
"""

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from backend import chats
from domain import AgentRole, ToolName

HANDOFF_PREFIX = "transfer_to_"

AGENTS: dict[str, str] = {
    AgentRole.RESEARCHER: "Дослідник",
    AgentRole.ANALYST: "Аналітик",
    AgentRole.WRITER: "Автор",
    AgentRole.SUPERVISOR: "Координатор",
}
TOOLS: dict[str, str] = {
    ToolName.SEARCH_PAPERS: "Шукає статті в arXiv",
    ToolName.SEARCH_GUIDE: "Шукає правила оцінювання в довіднику",
    ToolName.READ_PAPER: "Читає текст статті",
    ToolName.SAVE_REVIEW: "Зберігає чернетку",
    ToolName.PUBLISH_REVIEW: "Публікує погоджений огляд",
}
AGENT_ACTIVITIES: dict[str, str] = {
    AgentRole.RESEARCHER: "Добирає джерела",
    AgentRole.ANALYST: "Аналізує докази",
    AgentRole.WRITER: "Готує відповідь або рев’ю",
}
NODE_ACTIVITIES = {
    "make_plan": "Складає план аналізу",
    "replan": "Перевіряє виконання плану",
}


class ActiveWork(BaseModel):
    """
    Поточна дія без тексту промпта, аргументів інструмента чи міркувань моделі.
    """

    agent: str
    activity: str


def _model_work(metadata: dict[str, Any]) -> ActiveWork:
    """
    Вибирає точнішу назву кроку планування або загальну дію спеціаліста.
    """
    agent = metadata.get("agent_name", AgentRole.SUPERVISOR)
    node = metadata.get("langgraph_node", "")
    activity = NODE_ACTIVITIES.get(node)

    if activity is None:
        activity = AGENT_ACTIVITIES.get(agent, "Обирає наступний крок дослідження")

    return ActiveWork(agent=agent, activity=activity)


class ProgressCallback(BaseCallbackHandler):
    """
    Записує початок роботи моделі та життєвий цикл інструментів у поточний чат.
    """

    run_inline = True

    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.pending: dict[UUID | str, ActiveWork] = {}

    def emit(self, work: ActiveWork) -> None:
        """
        Замінює технічну роль на зрозумілу назву перед записом у БД.
        """
        agent_name = AGENTS.get(work.agent, "Координатор")
        chats.add_event(self.thread_id, agent_name, work.activity)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID | str,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Показує дію спеціаліста, не виводячи повідомлень і прихованих міркувань.
        """
        work = _model_work(metadata or {})
        self.emit(work)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID | str,
        metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Запам’ятовує відому дію, щоб її завершення належало тому самому агенту.
        """
        name = serialized.get("name", "")
        agent = (metadata or {}).get("agent_name", AgentRole.SUPERVISOR)
        activity = TOOLS.get(name)

        if name.startswith(HANDOFF_PREFIX):
            target = name.removeprefix(HANDOFF_PREFIX)
            activity = "Передає завдання: " + AGENTS.get(target, "спеціаліст")

        if activity is None:
            return

        work = ActiveWork(agent=agent, activity=activity)
        self.pending[run_id] = work
        self.emit(work)

    def on_tool_end(self, output: object, *, run_id: UUID | str, **kwargs) -> None:
        """
        Позначає завершення інструмента без копіювання його результату в подію.
        """
        work = self.pending.pop(run_id, None)

        if work is not None:
            completed = ActiveWork(
                agent=work.agent, activity="Завершено: " + work.activity.lower()
            )
            self.emit(completed)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID | str, **kwargs
    ) -> None:
        """
        Завершує запис активного інструмента, не розкриваючи службові деталі помилки.
        """
        work = self.pending.pop(run_id, None)

        if work is not None:
            self.emit(ActiveWork(agent=work.agent, activity="Помилка інструмента"))
