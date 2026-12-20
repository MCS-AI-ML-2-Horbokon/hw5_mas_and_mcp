"""
Спільні доменні моделі та значення, які зберігаються й передаються клієнтам.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AgentRole(StrEnum):
    RESEARCHER = "research_agent"
    ANALYST = "analysis_agent"
    WRITER = "writer_agent"
    SUPERVISOR = "supervisor"
    PUBLISHER = "publisher"
    MANAGER = "manager"


class ToolName(StrEnum):
    SEARCH_PAPERS = "search_papers"
    READ_PAPER = "get_paper_content"
    SEARCH_GUIDE = "search_knowledge"
    SAVE_REVIEW = "save_review"
    PUBLISH_REVIEW = "publish_review"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    PUBLISHED = "published"


class ApprovalAction(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class PlanAction(StrEnum):
    CONTINUE = "continue"
    REPLAN = "replan"
    FINISH = "finish"


class Approval(BaseModel):
    """
    Явне рішення людини, окреме від звичайного повідомлення в чаті.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    action: ApprovalAction = Field(strict=False)
    content: str | None = Field(default=None, min_length=1, max_length=100_000)


class GuideExcerpt(BaseModel):
    """
    Знайдене правило разом із джерелом, яке пояснює його походження.
    """

    id: str
    text: str
    source: str
    section: str


class GuideRule(GuideExcerpt):
    title: str


class ReviewSummary(BaseModel):
    review_id: str
    title: str


class ReviewDocument(ReviewSummary):
    content: str
    status: ReviewStatus


class ReviewRecord(ReviewDocument):
    """
    Документ із бази зі збереженим часом створення.
    """

    created_at: str


class SavedReview(ReviewDocument):
    """
    Результат збереження документа з адресою для перегляду.
    """

    url: str


class ReviewCapture(BaseModel):
    """
    Контекст збору результату save_review під час делегації CrewAI.
    """

    review: SavedReview | None = None


class DraftLink(BaseModel):
    title: str
    url: str


class ChatMessage(BaseModel):
    """
    Повідомлення історії; HTML додається лише на межі HTTP-відповіді.
    """

    role: MessageRole
    content: str
    url: str | None = None
    draft_url: str | None = None
    html: str | None = None


class ChatEvent(BaseModel):
    id: int
    agent: str
    activity: str
    created_at: str


class ChatSummary(BaseModel):
    thread_id: str
    title: str


class ThreadReference(BaseModel):
    thread_id: str


class RenderedReview(ReviewSummary):
    status: ReviewStatus
    html: str


class ChatRecord(ChatSummary):
    """
    Збережений діалог разом із подіями та поточним очікуванням публікації.
    """

    messages: list[ChatMessage]
    draft: DraftLink | None
    busy: bool
    error: str
    updated_at: str
    events: list[ChatEvent]


class ChatTurnResponse(BaseModel):
    """
    Публічний результат завершеного ходу чату.
    """

    thread_id: str
    content: str
    draft: DraftLink | None
    publication: str
    publication_url: str | None
