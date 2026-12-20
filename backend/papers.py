"""
Пошук arXiv, читання HTML/PDF та єдиний MCP-інструмент отримання текстів джерел.
"""

import asyncio
from enum import StrEnum
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import quote

import arxiv
import httpx
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import MAX_PAPER_TEXT_CHARS
from domain import ToolName
from guardrails import ContentArgs, check_input, redact_pii, validate_arguments

PAPERS_LIMIT = 5
RETRY_LIMIT = 3


class SourceFormat(StrEnum):
    HTML = "html"
    PDF = "pdf"


class PaperResult(BaseModel):
    paper_id: str = Field(description="Arxiv ID або URL вебджерела")
    title: str = Field(description="Title")
    abstract: str = Field(description="Abstract")


class PaperContent(PaperResult):
    content: str = Field(
        description="Витягнутий текст статті або причина недоступності"
    )
    source_format: SourceFormat | None
    complete: bool = Field(
        description="Текст отримано без обрізання; зображення й код не перевірено"
    )


class ExtractedText(BaseModel):
    """
    Результат читання без метаданих пошукової видачі.
    """

    content: str
    source_format: SourceFormat | None
    complete: bool


async def search_papers(query: str) -> list[PaperResult]:
    """
    Знайти до 5 статей arXiv за коротким query (1–500 символів).

    Повертає точні paper_id, назви та анотації; мережеві помилки передає MCP-клієнту.
    """
    validate_arguments(ToolName.SEARCH_PAPERS, {"query": query})
    client = arxiv.Client(num_retries=RETRY_LIMIT)
    search = arxiv.Search(
        query=query,
        max_results=PAPERS_LIMIT,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = await asyncio.to_thread(lambda: list(client.results(search)))
    return [
        PaperResult(
            paper_id=paper.get_short_id(), title=paper.title, abstract=paper.summary
        )
        for paper in papers
    ]


async def download_paper(paper_id: str) -> str:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        paper_id = quote(paper_id, safe="")
        response = await client.get(f"https://arxiv.org/html/{paper_id}")
        response.raise_for_status()
        return response.text


async def get_paper_content(
    paper_ids: list[str] | None = None,
    urls: list[str] | None = None,
) -> list[PaperContent]:
    """
    Прочитати загалом 1–5 джерел: paper_ids для arXiv ID або urls для HTTP(S) HTML/PDF.

    Повертає метадані та весь витягнутий текст HTML; якщо HTML недоступний,
    читає PDF. complete=True означає відсутність обрізання тексту, а не
    перевірку графіків чи відтворення експериментів. Текст понад дозволений
    розмір або заблокований guardrail не повертається частково: complete=False.
    """
    ContentArgs(paper_ids=paper_ids, urls=urls)
    from backend.web_content import read_url

    web_results = [await read_url(url) for url in urls or []]
    if not paper_ids:
        return web_results

    client = arxiv.Client(num_retries=RETRY_LIMIT)
    search = arxiv.Search(
        id_list=paper_ids,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    papers = await asyncio.to_thread(lambda: list(client.results(search)))
    for paper in papers:
        paper_id = paper.get_short_id()
        text = await readable_content(paper_id)
        web_results.append(
            PaperContent(
                paper_id=paper_id,
                title=paper.title,
                abstract=paper.summary,
                content=text.content,
                source_format=text.source_format,
                complete=text.complete,
            )
        )

    return web_results


class PaperText(HTMLParser):
    # Прибираємо розмітку й виконуваний вміст перед передаванням агенту.
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0
        self.in_article = False
        self.has_article = False

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.in_article = True
            self.has_article = True

        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag == "article":
            self.in_article = False

        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if self.in_article and not self.hidden:
            self.parts.append(data)


def extract_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("PDF захищений і не може бути прочитаний")

    pages = [page.extract_text() or "" for page in reader.pages]
    if not pages or any(not page.strip() for page in pages):
        raise ValueError("PDF містить сторінки без текстового шару; потрібен OCR")

    return "\n\n".join(pages)


async def download_pdf(paper_id: str) -> str:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        response = await client.get(f"https://arxiv.org/pdf/{quote(paper_id, safe='')}")
        response.raise_for_status()

    return await asyncio.to_thread(extract_pdf, response.content)


async def readable_content(paper_id: str) -> ExtractedText:
    """
    Читає arXiv HTML або PDF й явно позначає відсутність повного тексту.
    """
    source_format = None
    try:
        try:
            parser = PaperText()
            parser.feed(await download_paper(paper_id))
            if not parser.has_article or not parser.parts:
                raise ValueError("HTML не містить тексту статті")

            text = " ".join(parser.parts)
            source_format = SourceFormat.HTML
        except httpx.HTTPError, ValueError:
            source_format = SourceFormat.PDF
            text = await download_pdf(paper_id)

        text = " ".join(text.split())
        if len(text) > MAX_PAPER_TEXT_CHARS:
            raise ValueError(
                f"Текст перевищує ліміт {MAX_PAPER_TEXT_CHARS} символів; його не обрізано й не передано"
            )

        text = redact_pii(check_input(text, max_length=MAX_PAPER_TEXT_CHARS))
        return ExtractedText(content=text, source_format=source_format, complete=True)
    except (httpx.HTTPError, PdfReadError, ValueError) as error:
        return ExtractedText(
            content=f"Повний текст недоступний: {error}. Не робіть висновків лише за анотацією.",
            source_format=source_format,
            complete=False,
        )
