"""
Читання публічних HTML/PDF за URL із перевіркою адрес і лімітів завантаження.
"""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin

import httpx
from pydantic import BaseModel
from pypdf.errors import PdfReadError

from backend.papers import PaperContent, PaperText, SourceFormat, extract_pdf
from config import MAX_PAPER_TEXT_CHARS
from guardrails import check_input, redact_pii

MAX_DOWNLOAD_BYTES = 10_000_000
DOWNLOAD_TIMEOUT_SECONDS = 30
MAX_DOWNLOAD_ATTEMPTS = 6


class DownloadedPage(BaseModel):
    """
    Завантажений документ із кінцевою адресою та параметрами декодування.
    """

    url: str
    content_type: str
    data: bytes
    encoding: str | None

    @property
    def is_pdf(self) -> bool:
        """
        Розпізнає PDF за MIME-типом або сигнатурою файлу.
        """
        return "application/pdf" in self.content_type or self.data.startswith(b"%PDF-")


async def public_address(url: httpx.URL) -> str:
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or url.port not in {None, 80, 443}
    ):
        raise ValueError(
            "Дозволені лише публічні HTTP(S) адреси без паролів і нестандартних портів"
        )

    records = await asyncio.to_thread(
        socket.getaddrinfo,
        url.host,
        url.port or (443 if url.scheme == "https" else 80),
        type=socket.SOCK_STREAM,
    )
    addresses = [str(record[4][0]) for record in records]
    if not addresses or any(
        not ipaddress.ip_address(address).is_global for address in addresses
    ):
        raise ValueError("Локальні та службові мережеві адреси заборонені")

    return addresses[0]


async def download_url(address: str) -> DownloadedPage:
    """
    Завантажує документ, перевіряючи адресу кожного перенаправлення та розмір.
    """
    url = httpx.URL(address)
    async with httpx.AsyncClient(
        timeout=DOWNLOAD_TIMEOUT_SECONDS, trust_env=False
    ) as client:
        for _ in range(MAX_DOWNLOAD_ATTEMPTS):
            ip = await public_address(url)
            # З'єднуємося з перевіреною IP, зберігаючи Host та перевірку TLS для домену.
            async with client.stream(
                "GET",
                url.copy_with(host=ip),
                headers={
                    "Host": url.netloc.decode(),
                    "User-Agent": "ResearchAssistant/1.0",
                },
                extensions={"sni_hostname": url.host},
            ) as response:
                if response.is_redirect:
                    url = httpx.URL(urljoin(str(url), response.headers["location"]))
                    continue

                response.raise_for_status()
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Документ перевищує ліміт завантаження 10 MB")

                    chunks.append(chunk)

                return DownloadedPage(
                    url=str(url),
                    content_type=response.headers.get("content-type", ""),
                    data=b"".join(chunks),
                    encoding=response.encoding,
                )

    raise ValueError("Забагато перенаправлень")


class WebText(PaperText):
    def __init__(self):
        super().__init__()
        self.body_parts = []
        self.in_body = False

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        if tag == "body":
            self.in_body = True

    def handle_endtag(self, tag):
        super().handle_endtag(tag)
        if tag == "body":
            self.in_body = False

    def handle_data(self, data):
        super().handle_data(data)
        if self.in_body and not self.hidden:
            self.body_parts.append(data)


async def read_url(url: str) -> PaperContent:
    """
    Витягує текст публічної сторінки або PDF, зберігаючи причину недоступності в результаті.
    """
    result = PaperContent(
        paper_id=url,
        title=url,
        abstract="Вебджерело; сторінка може містити лише анотацію",
        content="",
        source_format=None,
        complete=False,
    )
    try:
        page = await download_url(url)
        result.title = page.url
        if page.is_pdf:
            text = await asyncio.to_thread(extract_pdf, page.data)
            result.source_format = SourceFormat.PDF
            result.complete = True
        elif "text/html" in page.content_type:
            parser = WebText()
            parser.feed(page.data.decode(page.encoding or "utf-8", errors="replace"))
            text = " ".join(parser.parts or parser.body_parts)
            result.source_format = SourceFormat.HTML
        else:
            raise ValueError("Підтримуються лише HTML і PDF")

        text = " ".join(text.split())
        if len(text) > MAX_PAPER_TEXT_CHARS:
            raise ValueError("Текст завеликий; частковий текст не повертається")

        result.content = redact_pii(check_input(text, max_length=MAX_PAPER_TEXT_CHARS))
    except (httpx.HTTPError, OSError, PdfReadError, ValueError) as error:
        result.complete = False
        result.content = f"Текст недоступний: {error}"

    return result
