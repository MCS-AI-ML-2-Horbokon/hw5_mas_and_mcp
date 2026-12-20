"""
API читання оглядів, безпечний рендеринг Markdown і видача зібраного SPA.
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from markdown_it import MarkdownIt

from backend import reviews
from config import ROOT
from domain import RenderedReview, ReviewRecord, ReviewStatus, ReviewSummary
from guardrails import sanitize_output

router = APIRouter()
frontend = ROOT / "frontend" / "dist"
markdown = MarkdownIt("commonmark", {"html": False})


def get_review(review_id: str, status: ReviewStatus | str) -> ReviewRecord:
    """
    Знаходить документ або повертає однаковий 404 для відсутнього й хибного ID.
    """
    try:
        item = reviews.get_review(review_id, status)
    except ValueError:
        raise HTTPException(404, "Огляд не знайдено") from None

    if item is None:
        raise HTTPException(404, "Огляд не знайдено")

    return item


def page() -> FileResponse:
    """
    Віддає зібраний SPA без кешування HTML, щоб нова збірка підхопилась після оновлення.
    """
    index = frontend / "index.html"
    if not index.is_file():
        raise HTTPException(
            503,
            "Зберіть сайт: npm --prefix frontend ci; npm --prefix frontend run build",
        )

    return FileResponse(index, headers={"Cache-Control": "no-cache"})


@router.get("/api/reviews")
def list_reviews() -> list[ReviewSummary]:
    """
    Повертає назви опублікованих оглядів для навігації.
    """
    return reviews.list_reviews()


def review_data(review_id: str, status: ReviewStatus | str) -> RenderedReview:
    """
    Перетворює збережений Markdown на безпечну HTML-відповідь.
    """
    item = get_review(review_id, status)
    return RenderedReview(
        review_id=item.review_id,
        title=item.title,
        status=item.status,
        html=markdown.render(sanitize_output(item.content)),
    )


@router.get("/api/reviews/{review_id}")
def published_review(review_id: str) -> RenderedReview:
    return review_data(review_id, ReviewStatus.PUBLISHED)


@router.get("/api/drafts/{review_id}")
def draft_review(review_id: str) -> RenderedReview:
    return review_data(review_id, ReviewStatus.DRAFT)


@router.get("/")
def index():
    return page()


@router.get("/chats/{thread_id}")
def chat_page(thread_id: str):
    return page()


@router.get("/reviews/{review_id}")
def review(review_id: str):
    get_review(review_id, ReviewStatus.PUBLISHED)
    return page()


@router.get("/drafts/{review_id}")
def draft(review_id: str):
    get_review(review_id, ReviewStatus.DRAFT)
    return page()
