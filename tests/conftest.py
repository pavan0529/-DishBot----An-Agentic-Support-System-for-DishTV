"""Offline test doubles. They test OUR code (routing, state, safety), not model quality.

No test here calls Anthropic or a real MongoDB.
"""
import hashlib
import json
import math
import re

import mongomock
import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback

from app.core.config import KNOWLEDGE_BASES, Settings
from app.database.connection import Repository
from app.ingestion import loaders
from app.ingestion.pipeline import ingest
from app.ingestion.seed_data import seed
from app.agents.nodes import Deps
from app.agents.retrieval import Retriever
from app.agents.workflow import DishBotWorkflow

DIMS = 384


class WordHashEmbedding(BaseEmbedding):
    """384-dim bag-of-words vectors: texts sharing words get similar vectors."""

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMS
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMS] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def _get_text_embedding(self, text): return self._vector(text)
    def _get_query_embedding(self, query): return self._vector(query)
    async def _aget_query_embedding(self, query): return self._vector(query)


class WordTokenizer:
    def encode(self, text: str, **_) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text)


def _between(prompt: str, start: str, end: str) -> str:
    match = re.search(re.escape(start) + r"(.*?)" + re.escape(end), prompt, re.S)
    return match.group(1).strip() if match else ""


class ScriptedLLM(CustomLLM):
    """A rule-based stand-in for the LLM. It answers each node's prompt with fixed logic:
    keywords decide the intent, regex extracts recharge details, etc. `calls` records
    which kind of prompt was sent, so tests can assert what the LLM was (not) used for."""

    calls: list = []
    invalid_supervisor: bool = False  # simulate invalid structured output
    rag_used: list = [1]
    leak: str = ""  # text that must never appear in any prompt (e.g. a secret)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=8000, num_output=512, model_name="scripted")

    def _kind(self, prompt: str) -> str:
        for marker, kind in (("router of DishBot", "supervisor"), ("Find which DishTV product", "product"),
                             ("Extract recharge details", "recharge"),
                             ("numbered reference passages", "rag"),
                             ("standalone search query", "rewrite"),
                             ("ONLY the product description", "product_answer")):
            if marker in prompt:
                return kind
        return "general"

    def _supervisor(self, prompt: str) -> dict:
        message = _between(prompt, "<<<USER_MESSAGE", "USER_MESSAGE>>>").lower()
        intent, sentiment, topic, label = "general_chat", "neutral", "none", None
        if any(w in message for w in ("human", "agent", "complaint", "manager")):
            intent = "escalate_support"
        elif any(w in message for w in ("history", "last recharges", "past recharges", "transactions")):
            intent = "history_check"
        elif "recharge" in message or re.fullmatch(r"(rs\.?|₹)?\s*\d+(\s*\w+ pack)?", message) \
                or "pack" in message and "recharge" in prompt.split("active_task:")[1][:20]:
            intent = "recharge_request"
        elif "techchefz" in message or "company" in message:
            intent = "company_info"
        elif any(w in message for w in ("hub", "hybrid", "dish hd", "price", "its ", "it ")) \
                and "error" not in message:
            intent = "product_inquiry"
        if intent in ("general_chat", "product_inquiry") and "recharge_awaiting_approval: yes" in prompt \
                and not any(w in message for w in ("hello", "history", "human")):
            intent = "recharge_request"  # what the real LLM is instructed to do
        if any(w in message for w in ("no signal", "error", "not working", "blank screen")):
            topic = "technical_issue"
            label = "no_signal" if "signal" in message else "error_301" if "301" in message else "other"
        if any(w in message for w in ("useless", "terrible", "furious", "worst")):
            sentiment = "negative"
        return {"intent": intent, "sentiment": sentiment, "topic": topic, "issue_label": label}

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
        kind = self._kind(prompt)
        self.calls.append(kind)
        if self.leak:
            assert self.leak not in prompt
        if kind == "supervisor":
            if self.invalid_supervisor:
                return CompletionResponse(text="this is not json at all")
            return CompletionResponse(text=json.dumps(self._supervisor(prompt)))
        if kind == "product":
            message = _between(prompt, "<<<", ">>>").lower()
            name = ("Dish SMRT Hub" if ("smrt" in message or "smart" in message) else
                    "Dish Hybrid" if "hybrid" in message else
                    "Dish HD" if "dish hd" in message else None)
            pronoun = name is None and bool(re.search(r"\b(it|its|this|that)\b", message))
            return CompletionResponse(text=json.dumps(
                {"product_name": name, "refers_to_previous": pronoun}))
        if kind == "recharge":
            message = _between(prompt, "<<<", ">>>")
            amount = re.search(r"(\d{2,6})", message)
            package = re.search(r"([A-Za-z]+ pack(?: [A-Z])?|Dummy Pack [A-C]|Gold|Silver)", message, re.I)
            return CompletionResponse(text=json.dumps({
                "amount": int(amount.group(1)) if amount else None,
                "package_name": package.group(1) if package else None}))
        if kind == "rag":
            return CompletionResponse(text=json.dumps(
                {"answer": "Grounded answer.", "used_references": self.rag_used}))
        if kind == "rewrite":
            return CompletionResponse(text="standalone: " + prompt.split("Last message:")[-1].strip()[:200])
        if kind == "product_answer":
            return CompletionResponse(text="Product answer from description.")
        return CompletionResponse(text="Hello! How can I help?")

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
        yield self.complete(prompt)


@pytest.fixture(autouse=True)
def offline_only(monkeypatch, request):
    """Offline tests can never spend credits or touch a real database: any real network
    connection fails, and the real MongoDB client cannot be created.
    Real tests (RUN_ANTHROPIC_TESTS=1, tests/test_real_anthropic.py) are exempt."""
    import os
    import socket

    import app.database.connection as database

    if request.node.get_closest_marker("live") and os.getenv("RUN_ANTHROPIC_TESTS") == "1":
        return
    local_model = bool(request.node.get_closest_marker("local_model") and os.getenv("RUN_LOCAL_MODEL_TESTS") == "1")
    real_connect = socket.socket.connect

    def guarded(self, address, *args, **kwargs):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1") and not local_model:
            raise AssertionError(f"Offline test tried to reach {address[0]}")
        if isinstance(address, tuple) and address[1] == 27017:
            raise AssertionError("Offline test tried to reach the real MongoDB")
        return real_connect(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded)

    def no_real_mongo(*args, **kwargs):
        raise AssertionError("Offline test tried to create a real MongoClient")

    monkeypatch.setattr(database, "MongoClient", no_real_mongo)


@pytest.fixture(autouse=True)
def keep_processed_file_untouched(tmp_path, monkeypatch):
    """Tests write the TechChefz text file to a temporary folder."""
    monkeypatch.setitem(
        loaders.LOADERS, "techchefz",
        lambda: loaders.load_techchefz(txt_path=tmp_path / "techchefz.txt"))


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, anthropic_api_key="sk-test-not-real",
                    vector_store_path=str(tmp_path / "storage"))


@pytest.fixture
def embed_model():
    return WordHashEmbedding(model_name="test-word-hash")


@pytest.fixture
def indexed(settings, embed_model):
    return [ingest(kb, settings, embed_model, WordTokenizer()) for kb in KNOWLEDGE_BASES]


@pytest.fixture
def mongo_db():
    db = mongomock.MongoClient().dishbot
    seed(db)
    return db


@pytest.fixture
def repo(mongo_db):
    return Repository(db=mongo_db)


@pytest.fixture
def llm():
    return ScriptedLLM(calls=[])


@pytest.fixture
def retriever(indexed, settings, embed_model):
    return Retriever(settings, lambda: embed_model)


@pytest.fixture
def deps(settings, llm, repo, retriever):
    return Deps(settings=settings, llm=llm, repo=repo, retriever=retriever)


@pytest.fixture
def bot(deps):
    """bot(message, user='user_001', conv='c1') -> result dict. A NEW workflow per call,
    like a server restart would give: only MongoDB carries the state."""
    async def send(message, user="user_001", conv="c1"):
        return await DishBotWorkflow(deps).chat(user_id=user, conversation_id=conv, message=message)
    return send
