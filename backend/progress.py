from langchain_core.callbacks import BaseCallbackHandler

from backend import chats

AGENTS = {
    "research_agent": "Дослідник",
    "analysis_agent": "Аналітик",
    "writer_agent": "Автор",
    "supervisor": "Координатор",
}
TOOLS = {
    "search_papers": "Шукає статті в arXiv",
    "search_knowledge": "Шукає правила оцінювання в довіднику",
    "get_paper_content": "Читає текст статті",
    "save_review": "Зберігає чернетку",
    "publish_review": "Публікує погоджений огляд",
}


class ProgressCallback(BaseCallbackHandler):
    run_inline = True

    def __init__(self, thread_id):
        self.thread_id = thread_id
        self.pending = {}

    def emit(self, agent, activity):
        chats.add_event(self.thread_id, AGENTS.get(agent, "Координатор"), activity)

    def on_chat_model_start(
        self, serialized, messages, *, run_id, metadata=None, **kwargs
    ):
        metadata = metadata or {}
        node = metadata.get("langgraph_node", "")
        agent = metadata.get("agent_name", "supervisor")
        activity = {
            "make_plan": "Складає план аналізу",
            "replan": "Перевіряє виконання плану",
        }.get(node)
        self.emit(
            agent,
            activity
            or {
                "research_agent": "Добирає джерела",
                "analysis_agent": "Аналізує докази",
                "writer_agent": "Готує відповідь або рев’ю",
            }.get(agent, "Обирає наступний крок дослідження"),
        )

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kwargs):
        name = serialized.get("name", "")
        agent = (metadata or {}).get("agent_name", "supervisor")
        activity = TOOLS.get(name)
        if name.startswith("transfer_to_"):
            activity = "Передає завдання: " + AGENTS.get(
                name.removeprefix("transfer_to_"), "спеціаліст"
            )
        if activity:
            self.pending[run_id] = (agent, activity)
            self.emit(agent, activity)

    def on_tool_end(self, output, *, run_id, **kwargs):
        if event := self.pending.pop(run_id, None):
            self.emit(event[0], "Завершено: " + event[1].lower())

    def on_tool_error(self, error, *, run_id, **kwargs):
        if event := self.pending.pop(run_id, None):
            self.emit(event[0], "Помилка інструмента")
