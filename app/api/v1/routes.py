"""FastAPI app with exactly three endpoints: GET /health, POST /rag/retrieve, POST /chat.

Demo only: there is no authentication, so keep it on 127.0.0.1 (see main.py).
"""
import logging
from contextlib import asynccontextmanager
from uuid import NAMESPACE_URL, uuid5

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pymongo.errors import PyMongoError

from app.core.config import BASE_DIR, KNOWLEDGE_BASES, get_settings
from app.database.connection import Repository
from app.ingestion.vector_store import (IndexIncompatibleError, IndexNotFoundError,
                                    incompatibilities, read_manifest)
from app.core.model_provider import (MESSAGES, MissingApiKeyError, StructuredOutputError, classify,
                            get_llm, redact)
import app.core.usage as usage
from app.schemas.models import ChatRequest, ChatResponse, RetrieveRequest, RetrieveResponse
from app.agents.nodes import Deps, arun
from app.agents.retrieval import Retriever
from app.core.tracing import setup_tracing
from app.agents.workflow import DishBotWorkflow

logger = logging.getLogger("dishbot")


HTTP_STATUS = {"invalid_key": 502, "no_permission": 502, "unsupported_model": 502,
               "no_credits": 429, "rate_limit": 429, "timeout": 504, "network": 503}


def to_http_error(error: Exception) -> HTTPException:
    """Turn any failure into a clear status without leaking secrets or stack traces."""
    seen, current = [], error
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    for e in seen:
        kind = classify(e)
        if kind:
            return HTTPException(HTTP_STATUS[kind], MESSAGES[kind])
        if isinstance(e, MissingApiKeyError):
            return HTTPException(503, "ANTHROPIC_API_KEY is not configured in the server's .env.")
        if isinstance(e, (IndexNotFoundError, IndexIncompatibleError)):
            return HTTPException(503, redact(str(e)))
        if isinstance(e, StructuredOutputError):
            return HTTPException(502, "The model returned an invalid structured answer.")
        if isinstance(e, PyMongoError):
            return HTTPException(503, "MongoDB is not reachable.")
    logger.error("Unhandled %s", type(error).__name__)
    return HTTPException(500, "The request could not be processed.")


def conversation_id_for_user(user_id: str) -> str:
    """One stable internal session per user, without changing stored state schemas.

    A new namespace avoids automatically resuming an old manually named conversation
    (especially a pending recharge); no old MongoDB documents need to be modified.
    """
    return f"auto-{uuid5(NAMESPACE_URL, 'dishbot:session:v1:' + user_id).hex}"


def create_app(settings=None, repo=None, retriever=None, llm=None) -> FastAPI:
    """The arguments exist so that tests can pass in fakes."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.tracing = setup_tracing(settings)
        app.state.repo = repo or Repository(settings)
        app.state.retriever = retriever or Retriever(settings)
        # The LLM object is built lazily so the server starts even without a key.
        app.state.llm = llm
        app.state.workflow = None
        yield
        app.state.repo.close()

    application = FastAPI(title="DishBot", version="1.0.0", lifespan=lifespan)

    def workflow(request: Request) -> DishBotWorkflow:
        state = request.app.state
        if state.workflow is None:
            if state.llm is None and settings.has_api_key and not settings.anthropic_data_approved:
                raise HTTPException(503, "Confirm organisational permission for Anthropic processing, then set ANTHROPIC_DATA_APPROVED=true in .env.")
            llm_object = state.llm or get_llm()  # raises MissingApiKeyError without a key
            state.workflow = DishBotWorkflow(
                Deps(settings=settings, llm=llm_object, repo=state.repo,
                     retriever=state.retriever))
        return state.workflow

    @application.get("/health")
    async def health(request: Request) -> dict:
        state = request.app.state
        mongo = await arun(state.repo.ping)
        indexes = {}
        for kb in KNOWLEDGE_BASES:
            manifest = read_manifest(settings, kb)
            indexes[kb] = ("missing" if manifest is None else
                           "incompatible" if incompatibilities(manifest, settings) else "ready")
        ready = (mongo and settings.has_api_key and (settings.anthropic_data_approved or llm is not None)
                 and all(v == "ready" for v in indexes.values()))
        return {
            "status": "ok" if ready else "degraded",
            "mongodb": mongo,
            "indexes": indexes,
            "anthropic_api_key_configured": settings.has_api_key,  # true/false only
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "embedding_provider": settings.embedding_provider,
            "embedding_dimensions": settings.embedding_dimensions,
            "embedding_api_cost_usd": 0,
            "anthropic_data_approved": settings.anthropic_data_approved,
            "phoenix_tracing": state.tracing,
            "estimated_anthropic_cost_usd_since_start": round(usage.TOTAL["cost_usd"], 6),
            "live_test_budget_usd": settings.live_test_budget_usd,
            "note": "Configuration only. Claude connectivity is not tested here; "
                    "run: uv run python -m app.core.model_provider --check",
        }

    @application.post("/rag/retrieve", response_model=RetrieveResponse)
    async def rag_retrieve(body: RetrieveRequest, request: Request) -> RetrieveResponse:
        try:
            kbs = [body.knowledge_base] if body.knowledge_base else list(KNOWLEDGE_BASES)
            chunks = await arun(request.app.state.retriever.retrieve, body.query, kbs)
        except Exception as error:
            raise to_http_error(error) from error
        return RetrieveResponse(query=body.query, results=chunks)

    @application.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        try:
            if not await arun(request.app.state.repo.ping):
                raise HTTPException(503, "MongoDB is not reachable.")
            result = await workflow(request).chat(
                user_id=body.user_id, conversation_id=conversation_id_for_user(body.user_id),
                message=body.message)
        except HTTPException:
            raise
        except Exception as error:
            raise to_http_error(error) from error
        return ChatResponse(response=result["response"], source=result["source"])

    # Serve the static frontend from / without adding OpenAPI endpoints.
    frontend_dir = BASE_DIR / "frontend"
    if frontend_dir.is_dir():
        application.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return application

