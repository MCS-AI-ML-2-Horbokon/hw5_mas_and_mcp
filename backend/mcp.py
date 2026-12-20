"""
Реєстрація MCP-інструментів, ресурсу довідника та шаблону дослідницького запиту.
"""

import asyncio

from fastmcp import FastMCP

from backend.knowledge import GUIDE
from backend.knowledge import search_knowledge as query_knowledge
from backend.papers import get_paper_content, search_papers
from backend.reviews import publish_review, save_review
from domain import GuideExcerpt, ToolName
from guardrails import check_input, redact_pii, validate_arguments
from prompts import MCP_REQUEST_PROMPT

mcp = FastMCP("Arxiv MCP")
for tool in (search_papers, get_paper_content, save_review, publish_review):
    mcp.tool(tool)


@mcp.tool
async def search_knowledge(query: str) -> list[GuideExcerpt]:
    """
    Знайти до 3 правил огляду у локальній ChromaDB за query (1–500 символів).

    Довідник містить правила цитування, оцінки доказів і публікації,
    а не фактичні результати статей. Кожен фрагмент має source та section.
    Gemini Embedding 2 обчислює вектори через OpenRouter; збережені вектори використовуються повторно.
    """
    validate_arguments(ToolName.SEARCH_GUIDE, {"query": query})
    return await asyncio.to_thread(query_knowledge, query)


@mcp.resource("review://guide")
def review_guide() -> str:
    """
    Read-only довідник правил цитування, оцінки доказів і публікації.
    """
    return "\n\n".join(
        f"{item.title}\n{item.text}\nДжерело: {item.source} ({item.section})"
        for item in GUIDE
    )


@mcp.prompt
def review_outline(question: str) -> str:
    """
    Передати question без зміни наміру: відповідь або явно запитане рев'ю.
    """
    question = redact_pii(check_input(question))
    return MCP_REQUEST_PROMPT.format(question=question)
