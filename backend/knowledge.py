import json
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from langchain_openai import OpenAIEmbeddings

from config import BASE_URL, EMBEDDING_MODEL, ROOT

# Адаптовано PersistentClient + upsert/query з hw3_library/tools.py.
# База містить правила огляду; твердження про статті беруться лише з arXiv.
GUIDE = json.loads((ROOT / "data" / "review_guide.json").read_text(encoding="utf-8"))


def search_knowledge(query: str, path=None, embeddings=None) -> list[dict]:
    """Пошук тематичних рекомендацій із джерелами в постійній ChromaDB."""
    embeddings = embeddings or OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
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
    if collection.metadata["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Модель embeddings змінилась: створіть новий каталог ChromaDB")
    texts = {item["id"]: item["title"] + "\n" + item["text"] for item in GUIDE}
    stored = collection.get(include=["documents"])
    existing = dict(zip(stored["ids"], stored["documents"]))
    missing = [item for item in GUIDE if existing.get(item["id"]) != texts[item["id"]]]
    if missing:
        documents = [texts[item["id"]] for item in missing]
        collection.upsert(
            ids=[item["id"] for item in missing],
            documents=documents,
            embeddings=embeddings.embed_documents(
                [f"title: {item['title']} | text: {item['text']}" for item in missing]
            ),
            metadatas=[
                {"source": item["source"], "section": item["section"]}
                for item in missing
            ],
        )
    found = collection.query(
        query_embeddings=[
            embeddings.embed_query(f"task: search result | query: {query}")
        ],
        n_results=3,
        include=["documents", "metadatas"],
    )
    return [
        {"id": key, "text": text, **metadata}
        for key, text, metadata in zip(
            found["ids"][0], found["documents"][0], found["metadatas"][0]
        )
    ]
