"""Pydantic V2 schemas used across the project."""
from datetime import date, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

KnowledgeBase = Literal["dishtv", "techchefz"]


# ---------- Source data ----------
class FaqRecord(BaseModel):
    """One record of the DishTV FAQ JSON."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    source_url: HttpUrl
    source_type: str
    extracted_on: date
    requires_live_verification: bool


class ProductDocument(BaseModel):
    """A document in products_collection."""

    product_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    source_url: HttpUrl


class RechargeTransaction(BaseModel):
    user_id: str
    transaction_id: str
    amount: int = Field(gt=0)
    package_name: str
    recharge_date: datetime
    status: str
    is_dummy: bool = True


# ---------- Index ----------
class IndexManifest(BaseModel):
    """Describes how an index was built, so we never mix incompatible vectors."""

    knowledge_base: KnowledgeBase
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    chunk_size: int
    chunk_overlap: int
    documents: int
    chunks: int
    source_fingerprint: str
    created_at: datetime
    # Older manifests lack these fields and must be rebuilt once.
    embedding_revision: str | None = None
    embedding_normalize: bool | None = None
    embedding_query_instruction: str | None = None


# ---------- Retrieval and API ----------
class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    knowledge_base: KnowledgeBase
    source: str
    metadata: dict


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)
    knowledge_base: KnowledgeBase | None = None  # None = search both


class RetrieveResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    status: str = "success"


class ChatRequest(BaseModel):
    """Input contract from the assignment."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=1000)
    user_id: str = Field(min_length=1, max_length=100)
    conversation_id: str = Field(min_length=1, max_length=100)


class ChatResponse(BaseModel):
    """Output contract from the assignment."""

    response: str
    source: str | None = None
    status: str = "success"


# ---------- Supervisor ----------
Intent = Literal["product_inquiry", "company_info", "recharge_request",
                 "history_check", "escalate_support", "general_chat"]
Sentiment = Literal["positive", "neutral", "negative"]
Topic = Literal["none", "dishtv_help", "technical_issue"]


class IntentResult(BaseModel):
    """What the Supervisor LLM must return. It classifies only; it never answers."""

    intent: Intent
    sentiment: Sentiment = "neutral"
    topic: Topic = "none"
    issue_label: str | None = Field(
        default=None, max_length=40,
        description="short snake_case label of a technical problem, e.g. no_signal")


# ---------- Recharge ----------
class RechargeDetails(BaseModel):
    """Assignment model (amount, package_name, user_id, user_confirmed), with slots that may
    still be empty while the bot asks for them. user_id is always taken from the API request,
    never from the LLM. user_confirmed is set only by application code after an exact Yes."""

    amount: int | None = Field(default=None, gt=0, le=100000)
    package_name: str | None = Field(default=None, min_length=1, max_length=60)
    user_id: str
    user_confirmed: bool = False
    operation_id: str = Field(default_factory=lambda: uuid4().hex[:12])

    def missing(self) -> list[str]:
        return [name for name in ("amount", "package_name") if getattr(self, name) is None]


class RechargeExtraction(BaseModel):
    """What the LLM extracts from one message. Nothing else is trusted from it."""

    amount: int | None = Field(default=None, description="amount in rupees, if stated")
    package_name: str | None = Field(default=None, description="pack name, if stated")


# ---------- Product / RAG LLM outputs ----------
class ProductQuery(BaseModel):
    product_name: str | None = Field(default=None, description="one of the known names, or null")
    refers_to_previous: bool = False


class RagAnswer(BaseModel):
    answer: str
    used_references: list[int] = Field(default_factory=list)


# ---------- Conversation state ----------
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationState(BaseModel):
    """Checkpointed in MongoDB after every turn, keyed by user_id + conversation_id."""

    conversation_id: str
    user_id: str
    latest_message: str = ""
    conversation_history: list[Turn] = Field(default_factory=list)
    current_intent: Intent | None = None
    last_product: str | None = None
    active_task: Literal["recharge"] | None = None
    pending_recharge_details: RechargeDetails | None = None
    awaiting_confirmation: bool = False
    issue_counter: int = 0
    last_issue: str | None = None
    sentiment: Sentiment = "neutral"
    sources: list[str] = Field(default_factory=list)
    ticket_id: str | None = None


class Reply(BaseModel):
    """What a worker node returns."""

    text: str
    source: str | None = None
    intent: str
