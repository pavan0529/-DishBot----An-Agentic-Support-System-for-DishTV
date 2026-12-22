import subprocess
import sys

import pytest

import app.core.model_provider as model_provider
from app.core.config import Settings
from app.core.model_provider import MissingApiKeyError, build_embedding_model, build_llm, redact

SECRET = "sk-ant-api03-SECRETSECRET1234567890"


def test_models_are_anthropic_and_local_with_expected_settings(monkeypatch):
    import llama_index.embeddings.huggingface as hf
    seen = {}
    def fake_embedding(**kwargs):
        seen.update(kwargs)
        return object()
    monkeypatch.setattr(hf, "HuggingFaceEmbedding", fake_embedding)
    settings = Settings(_env_file=None, anthropic_api_key=SECRET)
    llm = build_llm(settings)
    build_embedding_model(settings.model_copy(update={"anthropic_api_key": ""}))
    assert llm.model == "claude-haiku-5-5" and llm.max_tokens == 300
    assert llm.max_retries == 0
    assert seen["model_name"] == "BAAI/bge-small-en-v1.5"
    assert seen["device"] == "cpu" and seen["normalize"] is True
    assert seen["max_length"] == 512 and seen["trust_remote_code"] is False
    assert "api_key" not in seen and settings.embedding_dimensions == 384


def test_missing_key_is_a_clear_error():
    with pytest.raises(MissingApiKeyError):
        build_llm(Settings(_env_file=None, anthropic_api_key=""))


def test_key_never_appears_in_repr_dump_or_settings():
    settings = Settings(_env_file=None, anthropic_api_key=SECRET)
    for obj in (build_llm(settings),):
        assert SECRET not in repr(obj) and SECRET not in str(obj.model_dump())
        assert SECRET not in obj.model_dump_json()
    assert SECRET not in repr(settings) and SECRET not in str(settings.model_dump())


def test_redact_removes_keys_from_error_text():
    assert SECRET not in redact(f"Incorrect API key provided: {SECRET}")


def test_no_secret_or_local_generative_llm_in_the_source_tree():
    from pathlib import Path

    root = Path(model_provider.__file__).resolve().parents[2]
    for path in root.rglob("*"):
        if path.suffix in {".py", ".md", ".toml", ".txt", ".example"} and ".venv" not in path.parts \
                and path.name != "uv.lock" and "tests" not in path.parts:
            text = path.read_text("utf-8", errors="ignore")
            assert not __import__("re").search(r"sk-[A-Za-z0-9]{20,}", text), path
            if path.suffix == ".py":
                assert "from llama_index.llms.huggingface" not in text.lower(), path
                assert "from llama_index.llms.openai" not in text.lower(), path
                assert "langgraph" not in text.lower(), path


def test_importing_the_app_does_not_initialize_embedding_weights():
    code = ("import sys, app.main; from app.core import model_provider; print('llama_index.embeddings.huggingface' in sys.modules "
            "or model_provider.get_embedding_model.cache_info().currsize != 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip().endswith("False"), out.stderr[-300:]


def test_offline_guard_blocks_real_network_and_real_mongo():
    import socket
    import app.database.connection as database
    with pytest.raises(AssertionError, match="api.anthropic.com"):
        socket.socket().connect(("api.anthropic.com", 443))
    with pytest.raises(AssertionError, match="real MongoDB"):
        socket.socket().connect(("127.0.0.1", 27017))
    with pytest.raises(AssertionError):
        database.MongoClient("mongodb://localhost:27017")


async def test_anthropic_structured_output_uses_tool_schema_and_output_cap(monkeypatch):
    from types import SimpleNamespace
    from llama_index.core.prompts import PromptTemplate
    from app.schemas.models import RechargeExtraction
    llm = build_llm(Settings(_env_file=None, anthropic_api_key=SECRET))
    seen = {}
    async def fake_chat(self, messages, **kwargs):
        seen.update(kwargs)
        return object()
    def fake_calls(self, response):
        return [SimpleNamespace(tool_name="RechargeExtraction", tool_kwargs={"amount":500, "package_name":"Gold"})]
    monkeypatch.setattr(type(llm), "achat", fake_chat)
    monkeypatch.setattr(type(llm), "get_tool_calls_from_response", fake_calls)
    result = await llm.astructured_predict(RechargeExtraction, PromptTemplate("Extract {text}"), text="500 Gold")
    assert result.amount == 500 and result.package_name == "Gold"
    assert seen["max_tokens"] == 300 and seen["tool_choice"]["name"] == "RechargeExtraction"
    assert "amount" in seen["tools"][0]["input_schema"]["properties"]
    assert "temperature" not in llm._get_all_kwargs()
