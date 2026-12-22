import httpx
import anthropic
import pytest
from fastapi.testclient import TestClient

from app.api.v1 import routes as app_module
from app.api.v1.routes import conversation_id_for_user, create_app, to_http_error
from app.database.connection import CHATS, RECHARGES
from app.schemas.models import ConversationState, RechargeDetails
from app.ingestion.vector_store import IndexNotFoundError
from app.core.model_provider import MissingApiKeyError, StructuredOutputError

SECRET = "sk-SECRETSECRET1234567890"


@pytest.fixture
def client(settings, repo, retriever, llm):
    with TestClient(create_app(settings, repo, retriever, llm)) as test_client:
        yield test_client


def test_exactly_three_endpoints(client):
    paths = {(path, method) for path, item in client.app.openapi()["paths"].items() for method in item}
    assert paths == {("/health", "get"), ("/rag/retrieve", "post"), ("/chat", "post")}


def test_health_reports_state_without_calling_anthropic(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["mongodb"] is True
    assert body["anthropic_api_key_configured"] is True and "sk-" not in str(body)
    assert body["llm_model"] == "claude-haiku-5-5" and body["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert body["indexes"] == {"dishtv": "ready", "techchefz": "ready"}


def test_health_degraded_without_key_or_index(tmp_path, repo, llm):
    from app.core.config import Settings
    bare = Settings(_env_file=None, anthropic_api_key="", vector_store_path=str(tmp_path / "none"))
    with TestClient(create_app(bare, repo, object(), llm)) as c:
        body = c.get("/health").json()
    assert body["status"] == "degraded" and body["anthropic_api_key_configured"] is False
    assert body["indexes"] == {"dishtv": "missing", "techchefz": "missing"}


def test_rag_retrieve_returns_top3_without_any_llm_call(client, llm):
    r = client.post("/rag/retrieve", json={"query": "What is error 301?", "knowledge_base": "dishtv"})
    body = r.json()
    assert r.status_code == 200 and len(body["results"]) == 3 and llm.calls == []
    assert {"chunk_id", "text", "score", "source"} <= set(body["results"][0])


def test_chat_contract_matches_mentor_update(client):
    r = client.post("/chat", json={"message": "Tell me about the Dish SMRT Hub",
                                   "user_id": "user_001"})
    assert r.status_code == 200
    assert set(r.json()) == {"response", "source", "status"} and r.json()["status"] == "success"
    assert r.json()["source"].startswith("http")


def test_chat_validates_input(client):
    assert client.post("/chat", json={"message": "", "user_id": "u"}).status_code == 422
    assert client.post("/chat", json={"message": "hi"}).status_code == 422
    assert client.post("/chat", json={"user_id": "u"}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "user_id": ""}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "user_id": "u", "conversation_id": "legacy"}).status_code == 422


def test_swagger_exposes_only_message_and_user_id(client):
    schema = client.app.openapi()["components"]["schemas"]["ChatRequest"]
    assert set(schema["properties"]) == {"message", "user_id"}
    assert set(schema["required"]) == {"message", "user_id"}
    assert schema["additionalProperties"] is False


def test_same_user_reuses_generated_session_after_restart(settings, repo, retriever, llm, mongo_db):
    user = "memory_demo"
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        first = c.post("/chat", json={"message": "Tell me about Dish HD", "user_id": user})
        assert first.status_code == 200 and first.json()["source"].startswith("http")
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        follow_up = c.post("/chat", json={"message": "what is its price?", "user_id": user})
        assert follow_up.status_code == 200
        assert follow_up.json()["source"] == first.json()["source"]
        other = c.post("/chat", json={"message": "what is its price?", "user_id": "different_user"})
        assert other.status_code == 200 and "Which product" in other.json()["response"]
    states = list(mongo_db[CHATS].find({"kind": "state", "user_id": user}))
    assert len(states) == 1 and states[0]["conversation_id"] == conversation_id_for_user(user)
    assert mongo_db[CHATS].count_documents({"kind": "turn", "user_id": user,
                                           "conversation_id": conversation_id_for_user(user)}) == 2
    assert conversation_id_for_user(user) != conversation_id_for_user("different_user")


def test_pending_recharge_approval_is_bound_to_user(settings, repo, retriever, llm, mongo_db):
    user = "approval_demo"
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        pending = c.post("/chat", json={"message": "recharge 300 on Gold", "user_id": user})
        assert pending.status_code == 200 and "Do you approve? (Yes/No)" in pending.json()["response"]
        stranger = c.post("/chat", json={"message": "Yes", "user_id": "other_user"})
        assert stranger.status_code == 200 and "nothing waiting" in stranger.json()["response"]
        assert mongo_db[RECHARGES].count_documents({"user_id": user}) == 0
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        approved = c.post("/chat", json={"message": "Yes", "user_id": user})
        assert approved.status_code == 200 and "successful" in approved.json()["response"]
        assert mongo_db[RECHARGES].count_documents({"user_id": user}) == 1
        repeated = c.post("/chat", json={"message": "Yes", "user_id": user})
        assert repeated.status_code == 200 and "nothing waiting" in repeated.json()["response"]
        assert mongo_db[RECHARGES].count_documents({"user_id": user}) == 1
        pending = c.post("/chat", json={"message": "recharge 300 on Gold", "user_id": user})
        assert pending.status_code == 200 and "Do you approve? (Yes/No)" in pending.json()["response"]
        cancelled = c.post("/chat", json={"message": "No", "user_id": user})
        assert cancelled.status_code == 200 and "cancelled" in cancelled.json()["response"]
        assert mongo_db[RECHARGES].count_documents({"user_id": user}) == 1


def test_legacy_pending_recharge_is_not_implicitly_resumed(client, repo, mongo_db):
    user = "legacy_user"
    state = ConversationState(user_id=user, conversation_id="legacy-manual-session",
                              active_task="recharge", awaiting_confirmation=True,
                              pending_recharge_details=RechargeDetails(user_id=user, amount=500,
                                                                       package_name="Gold"))
    repo.save_state(state)
    response = client.post("/chat", json={"message": "Yes", "user_id": user})
    assert response.status_code == 200 and "nothing waiting" in response.json()["response"]
    assert mongo_db[RECHARGES].count_documents({"user_id": user}) == 0
    assert repo.load_state(user, "legacy-manual-session").awaiting_confirmation is True


def test_ten_end_to_end_swagger_scenarios(client):
    """The scenarios you will demo in Swagger UI, in order."""
    def say(message, user="user_001"):
        r = client.post("/chat", json={"message": message, "user_id": user})
        assert r.status_code == 200, r.text
        return r.json()

    first = say("Tell me about the Dish SMRT Hub")                                        # 1 product
    assert first["source"].startswith("http")
    follow_up = say("what is its price?")                                                 # 2 follow-up
    assert follow_up["source"] == first["source"]
    assert say("What does TechChefz do?")["source"]                                       # 3 RAG
    assert "Do you approve? (Yes/No)" in say("recharge 300 on Gold")["response"]          # 4 HITL ask
    assert "successful" in say("Yes")["response"]                                         # 5 approved
    assert "Gold" in say("show my recharge history")["response"]                          # 6 history
    assert "ticket ID" in say("I want to talk to a human agent")["response"]              # 7 escalate
    assert "Which product" in say("what is its price?", user="other_demo_user")["response"]           # 8 isolation
    assert "nothing waiting" in say("Yes", user="other_demo_user")["response"]                        # 9 unsolicited yes
    assert say("Hello there")["response"]                                                 # 10 general


def _status(error):
    return to_http_error(error)


def _response(code):
    return httpx.Response(code, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


@pytest.mark.parametrize("error, code", [
    (MissingApiKeyError("x"), 503),
    (anthropic.AuthenticationError("bad", response=_response(401), body=None), 502),
    (anthropic.PermissionDeniedError("no", response=_response(403), body=None), 502),
    (anthropic.NotFoundError("model", response=_response(404), body=None), 502),
    (anthropic.RateLimitError("slow down", response=_response(429), body=None), 429),
    (anthropic.BadRequestError("Your credit balance is too low", response=_response(400), body=None), 429),
    (anthropic.APITimeoutError(request=httpx.Request("POST", "https://x")), 504),
    (anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), 503),
    (IndexNotFoundError("run ingestion"), 503),
    (StructuredOutputError("bad json"), 502),
    (RuntimeError("boom"), 500),
])
def test_errors_become_clean_http_statuses(error, code):
    result = _status(error)
    assert result.status_code == code and SECRET not in str(result.detail)


def test_quota_and_rate_limit_have_different_messages():
    quota = _status(anthropic.BadRequestError("Your credit balance is too low", response=_response(400), body=None))
    rate = _status(anthropic.RateLimitError("rate", response=_response(429), body=None))
    assert "no credits" in quota.detail and "rate limit" in rate.detail


def test_error_chain_is_unwrapped():
    try:
        try:
            raise anthropic.AuthenticationError(f"bad key {SECRET}", response=_response(401), body=None)
        except Exception as inner:
            raise RuntimeError("workflow step failed") from inner
    except Exception as outer:
        result = _status(outer)
    assert result.status_code == 502 and SECRET not in result.detail


def test_chat_returns_503_when_mongodb_is_down(settings, retriever, llm, repo):
    repo.ping = lambda: False
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        r = c.post("/chat", json={"message": "hi", "user_id": "u"})
    assert r.status_code == 503


def test_chat_without_key_is_a_clear_503_and_server_still_starts(tmp_path, repo, retriever, monkeypatch):
    from app.core.config import Settings
    import app.core.model_provider as model_provider
    no_key = Settings(_env_file=None, anthropic_api_key="", vector_store_path=str(tmp_path))
    monkeypatch.setattr(model_provider, "get_settings", lambda: no_key)
    model_provider.get_llm.cache_clear()
    monkeypatch.setattr(app_module, "get_llm", model_provider.get_llm)
    with TestClient(create_app(no_key, repo, retriever, None)) as c:
        r = c.post("/chat", json={"message": "hi", "user_id": "u"})
    model_provider.get_llm.cache_clear()
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_anthropic_failure_during_chat_is_mapped_and_not_leaked(settings, repo, retriever, llm, monkeypatch):
    def fail(*a, **k):
        raise anthropic.BadRequestError(f"Your credit balance is too low {SECRET}", response=_response(400), body=None)
    monkeypatch.setattr(type(llm), "complete", fail)  # every LLM call fails (undone after the test)
    with TestClient(create_app(settings, repo, retriever, llm)) as c:
        r = c.post("/chat", json={"message": "Hello", "user_id": "u"})
    assert r.status_code == 429 and SECRET not in r.text


def test_chat_requires_approval_before_real_provider(settings, repo, retriever, monkeypatch):
    from unittest.mock import Mock
    build = Mock(side_effect=AssertionError("must not call provider"))
    monkeypatch.setattr(app_module, "get_llm", build)
    with TestClient(create_app(settings, repo, retriever)) as c:
        response = c.post("/chat", json={"message":"Hello", "user_id":"u"})
        assert response.status_code == 503 and "ANTHROPIC_DATA_APPROVED" in response.json()["detail"]
    build.assert_not_called()


def test_retrieval_does_not_require_anthropic_key(settings, repo, retriever):
    no_key = settings.model_copy(update={"anthropic_api_key": ""})
    with TestClient(create_app(no_key, repo, retriever)) as c:
        response = c.post("/rag/retrieve", json={"query":"What is error 301?", "knowledge_base":"dishtv"})
        assert response.status_code == 200 and len(response.json()["results"]) == 3
