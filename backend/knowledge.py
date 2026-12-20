"""
Семантичний пошук методичних правил у ChromaDB з embeddings через OpenRouter.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from langchain_openai import OpenAIEmbeddings
from pydantic import TypeAdapter

from config import BASE_URL, EMBEDDING_MODEL, ROOT
from domain import GuideExcerpt, GuideRule

# Адаптовано PersistentClient + upsert/query з hw3_library/tools.py.
# База містить правила огляду; твердження про статті беруться лише з arXiv.
GUIDE = TypeAdapter(list[GuideRule]).validate_json(
    (ROOT / "data" / "review_guide.json").read_text(encoding="utf-8")
)


class GuideEmbeddings(Protocol):
    """
    Мінімальний контракт embeddings, потрібний індексації та пошуку довідника.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def search_knowledge(
    query: str,
    path: str | Path | None = None,
    embeddings: GuideEmbeddings | None = None,
) -> list[GuideExcerpt]:
    """
    Пошук тематичних рекомендацій із джерелами в постійній ChromaDB.
    """
    embeddings = embeddings or OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=BASE_URL,  # ty:ignore[unknown-argument]
        api_key=os.environ["OPENROUTER_API_KEY"],  # ty:ignore[unknown-argument]
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
        request_timeout=60,
        max_retries=1,
    )
    collection = chromadb.PersistentClient(
        path=str(path or ROOT / "chroma_db")
    ).get_or_create_collection(
        "review_guide_" + EMBEDDING_MODEL.replace("/", "_").replace("-", "_"),
        embedding_function=None,
        metadata={"embedding_model": EMBEDDING_MODEL},
    )
    if (
        not collection.metadata
        or collection.metadata["embedding_model"] != EMBEDDING_MODEL
    ):
        raise ValueError("Модель embeddings змінилась: створіть новий каталог ChromaDB")

    texts = {item.id: item.title + "\n" + item.text for item in GUIDE}
    stored = collection.get(include=["documents"])
    existing = dict(zip(stored["ids"], stored["documents"] or []))
    missing = [item for item in GUIDE if existing.get(item.id) != texts[item.id]]
    if missing:
        documents = [texts[item.id] for item in missing]
        vectors: list[Sequence[float]] = [
            vector
            for vector in embeddings.embed_documents(
                [f"title: {item.title} | text: {item.text}" for item in missing]
            )
        ]
        collection.upsert(
            ids=[item.id for item in missing],
            documents=documents,
            embeddings=vectors,
            metadatas=[
                {"source": item.source, "section": item.section} for item in missing
            ],
        )

    found = collection.query(
        query_embeddings=[embeddings.embed_query(f"task: search result | query: {query}")],
        n_results=3,
        include=["documents", "metadatas"],
    )
    documents = found["documents"]
    metadatas = found["metadatas"]
    if documents is None or metadatas is None:
        raise ValueError("ChromaDB не повернула текст або метадані правил")

    return [
        GuideExcerpt.model_validate(
            {
                "id": key,
                "text": text,
                "source": metadata["source"],
                "section": metadata["section"],
            }
        )
        for key, text, metadata in zip(found["ids"][0], documents[0], metadatas[0])
    ]
