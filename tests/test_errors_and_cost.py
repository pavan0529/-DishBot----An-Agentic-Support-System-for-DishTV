"""Anthropic error classes, retry rules, cancelled ingestion and cost tracking (all offline)."""
import httpx
import anthropic
import pytest

import app.core.model_provider as model_provider
import app.core.usage as usage
from app.core.model_provider import classify, friendly, retry_async, retry_sync

SECRET = "sk-SECRETSECRET1234567890"


def err(cls, message, code):
    response = httpx.Response(code, request=httpx.Request("POST", "https://api.anthropic.com/v1/x"))
    return cls(message, response=response, body=None)


CASES = {
    "invalid_key": err(anthropic.AuthenticationError, f"Incorrect API key {SECRET}", 401),
    "unsupported_model": err(anthropic.NotFoundError, "The model `retired-model` has been deprecated", 404),
    "no_credits": err(anthropic.BadRequestError, "Your credit balance is too low", 400),
    "rate_limit": err(anthropic.RateLimitError, "Rate limit reached for requests", 429),
    "no_permission": err(anthropic.PermissionDeniedError, "no access", 403),
}


@pytest.mark.parametrize("kind", CASES)
def test_each_error_gets_its_own_class_and_a_short_key_free_message(kind):
    assert classify(CASES[kind]) == kind
    assert SECRET not in friendly(CASES[kind]) and "\n" not in friendly(CASES[kind])


def test_network_and_timeout_are_temporary():
    request = httpx.Request("POST", "https://x")
    assert classify(anthropic.APIConnectionError(request=request)) == "network"
    assert classify(anthropic.APITimeoutError(request=request)) == "timeout"


@pytest.mark.parametrize("kind", ["invalid_key", "unsupported_model", "no_credits", "no_permission"])
def test_permanent_errors_are_never_retried(kind, monkeypatch):
    monkeypatch.setattr(model_provider.time, "sleep", lambda s: None)
    calls = []

    def call():
        calls.append(1)
        raise CASES[kind]

    with pytest.raises(type(CASES[kind])):
        retry_sync(call, retries=3)
    assert len(calls) == 1


def test_temporary_errors_are_retried_a_bounded_number_of_times(monkeypatch):
    monkeypatch.setattr(model_provider.time, "sleep", lambda s: None)
    calls = []

    def call():
        calls.append(1)
        raise CASES["rate_limit"]

    with pytest.raises(anthropic.RateLimitError):
        retry_sync(call, retries=2)
    assert len(calls) == 3  # first try + 2 retries


async def test_async_retry_recovers_from_a_temporary_error(monkeypatch):
    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(model_provider.asyncio, "sleep", no_sleep)
    attempts = []

    async def call():
        attempts.append(1)
        if len(attempts) < 2:
            raise CASES["rate_limit"]
        return "ok"

    assert await retry_async(call, retries=2) == "ok" and len(attempts) == 2


def test_local_embedding_does_not_need_anthropic_key(monkeypatch):
    from app.core.config import Settings
    import llama_index.embeddings.huggingface as hf
    seen = []
    def fake(**kwargs):
        seen.append(kwargs)
        return object()
    monkeypatch.setattr(hf, "HuggingFaceEmbedding", fake)
    model_provider.build_embedding_model(Settings(_env_file=None, anthropic_api_key=""))
    assert seen and "api_key" not in seen[0]
    assert usage.estimate_embedding_cost(10_000_000) == 0


def test_wrong_provider_in_env_gives_a_helpful_message():
    from app.core.config import Settings
    with pytest.raises(ValueError, match="terminal variables"):
        model_provider.build_llm(Settings(_env_file=None, anthropic_api_key=SECRET,
                                          llm_provider="huggingface"))


# ---------- ingestion ----------
def test_ingestion_cli_runs_locally_without_key_or_confirmation(monkeypatch, settings, capsys):
    import types
    from app.ingestion import pipeline
    from conftest import WordHashEmbedding, WordTokenizer
    bare = settings.model_copy(update={"anthropic_api_key": ""})
    monkeypatch.setattr(pipeline, "get_settings", lambda: bare)
    monkeypatch.setattr(model_provider, "get_embedding_model", lambda: WordHashEmbedding(model_name="t"))
    monkeypatch.setattr(model_provider, "get_tokenizer", lambda: WordTokenizer())
    def unexpected(*args):
        pytest.fail("Local ingestion must not need a paid provider or upload approval")
    monkeypatch.setattr(model_provider, "get_llm", unexpected)
    monkeypatch.setattr("builtins.input", unexpected)
    called = []
    monkeypatch.setattr("app.ingestion.retrieval_check.run_check", lambda: called.append(1) or True)
    args = types.SimpleNamespace(kb=None, rebuild=True, yes=False, skip_check=False)
    assert pipeline.run(args) == 0 and called == [1]
    assert "Embedding API cost: $0.00" in capsys.readouterr().out


def test_main_prints_a_short_message_instead_of_a_traceback(monkeypatch, capsys):
    from app.ingestion import pipeline

    def fail(args):
        raise CASES["no_credits"]

    monkeypatch.setattr(pipeline, "run", fail)
    monkeypatch.setattr("sys.argv", ["pipeline"])
    assert pipeline.main() == 1
    out = capsys.readouterr().out
    assert "no credits" in out and "Traceback" not in out and "failed builds do not replace an index" in out


def test_retrieval_check_reports_incompatible_index_without_traceback(settings, capsys, monkeypatch):
    from app.ingestion import retrieval_check
    monkeypatch.setattr(retrieval_check, "run_check", lambda: (_ for _ in ()).throw(
        __import__("app.ingestion.vector_store", fromlist=["x"]).IndexIncompatibleError("built differently")))
    assert retrieval_check.main() == 1
    assert "skipped" in capsys.readouterr().out


# ---------- cost tracking ----------
def test_cost_uses_anthropic_separate_cache_token_prices():
    # 1M uncached + 400k cache reads + 200k cache writes + 1M output
    cost = usage.llm_cost(1_000_000, 400_000, 1_000_000, 200_000)
    assert cost == pytest.approx(0.10 + 0.4 * 0.01 + 0.2 * 0.125 + 0.50)


async def test_chat_records_usage_per_worker_and_in_the_turn_document(bot, repo, monkeypatch):
    from llama_index.core.base.llms.types import ChatResponse, ChatMessage
    from llama_index.core.instrumentation.events.llm import LLMChatEndEvent

    class Usage:
        input_tokens, output_tokens = 800, 100
        cache_read_input_tokens = 200
        cache_creation_input_tokens = 0

    handler = usage.UsageHandler()
    original = usage.start_request

    def start():
        result = original()
        response = ChatResponse(message=ChatMessage(role="assistant", content="x"), raw=type("R", (), {"usage": Usage})())
        usage.current_worker.set("supervisor")
        handler.handle(LLMChatEndEvent(messages=[], response=response))
        return result

    monkeypatch.setattr("app.agents.workflow.start_request", start)
    await bot("Hello there")
    turn = repo.db["chats_collection"].find_one({"kind": "turn"})
    assert turn["usage"]["input_tokens"] == 800 and turn["usage"]["output_tokens"] == 100
    assert turn["usage"]["cached_tokens"] == 200
    assert turn["usage"]["estimated_cost_usd"] == pytest.approx(
        (800 * 0.10 + 200 * 0.01 + 100 * 0.50) / 1e6, rel=1e-3)
    assert "supervisor" in turn["usage"]["by_worker"]
