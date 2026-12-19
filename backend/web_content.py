import asyncio
import ipaddress
import socket
from urllib.parse import urljoin

import httpx
from pypdf.errors import PdfReadError

from backend.papers import PaperText, extract_pdf
from config import MAX_PAPER_TEXT_CHARS
from guardrails import check_input, redact_pii

MAX_DOWNLOAD_BYTES = 10_000_000


async def public_address(url):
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
    addresses = [record[4][0] for record in records]
    if not addresses or any(
        not ipaddress.ip_address(address).is_global for address in addresses
    ):
        raise ValueError("Локальні та службові мережеві адреси заборонені")
    return addresses[0]


async def download_url(address):
    url = httpx.URL(address)
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        for _ in range(6):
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
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Документ перевищує ліміт завантаження 10 MB")
                    chunks.append(chunk)
                return (
                    str(url),
                    response.headers.get("content-type", ""),
                    b"".join(chunks),
                    response.encoding,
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


async def read_url(url):
    result = {
        "paper_id": url,
        "title": url,
        "abstract": "Вебджерело; сторінка може містити лише анотацію",
        "source_format": None,
        "complete": False,
    }
    try:
        final_url, content_type, data, encoding = await download_url(url)
        result["title"] = final_url
        if "application/pdf" in content_type or data.startswith(b"%PDF-"):
            text = await asyncio.to_thread(extract_pdf, data)
            result.update(source_format="pdf", complete=True)
        elif "text/html" in content_type:
            parser = WebText()
            parser.feed(data.decode(encoding or "utf-8", errors="replace"))
            text = " ".join(parser.parts or parser.body_parts)
            result.update(source_format="html")
        else:
            raise ValueError("Підтримуються лише HTML і PDF")
        text = " ".join(text.split())
        if len(text) > MAX_PAPER_TEXT_CHARS:
            raise ValueError("Текст завеликий; частковий текст не повертається")
        result["content"] = redact_pii(
            check_input(text, max_length=MAX_PAPER_TEXT_CHARS)
        )
    except (httpx.HTTPError, OSError, PdfReadError, ValueError) as error:
        result.update(complete=False, content=f"Текст недоступний: {error}")
    return result
