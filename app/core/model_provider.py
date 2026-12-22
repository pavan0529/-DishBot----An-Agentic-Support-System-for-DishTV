"""The only file that creates the Anthropic LLM and embedding model, and the only place that
decides which Anthropic errors are worth retrying.

Check your key, model access and credits (makes tiny real calls):
    uv run python -m app.core.model_provider --check
"""
import asyncio
import re
import sys
import time
from functools import lru_cache

import anthropic

from app.core.config import Settings, get_settings


class MissingApiKeyError(RuntimeError):
    pass


class StructuredOutputError(RuntimeError):
    """The LLM did not return valid structured output, even after one retry."""


def redact(text: str) -> str:
    """Remove anything that looks like an API key from text before it is shown or logged."""
    return re.sub(r"sk-[A-Za-z0-9_\-\*\.]{4,}", "sk-***", str(text))


# ---------- error classes ----------
PERMANENT = {"invalid_key", "no_permission", "unsupported_model", "no_credits"}
MESSAGES = {
    "invalid_key": "Anthropic rejected the API key. Check ANTHROPIC_API_KEY in your .env.",
    "no_permission": "This API key has no permission for that model or action.",
    "unsupported_model": "Anthropic says the model does not exist, is deprecated or is not "
                         "available to this key. Check LLM_MODEL in .env.",
    "no_credits": "The Anthropic account has no credits left. Add credits, then try again.",
    "rate_limit": "Anthropic rate limit reached. Please retry shortly.",
    "timeout": "Anthropic timed out. Please retry.",
    "network": "Could not reach Anthropic (network problem).",
}


def classify(error: BaseException) -> str | None:
    """Name of the Anthropic problem, or None when it is not an Anthropic error."""
    text = str(error).lower()
    if isinstance(error, anthropic.AuthenticationError):
        return "invalid_key"
    if isinstance(error, anthropic.PermissionDeniedError):
        return "no_permission"
    if isinstance(error, anthropic.NotFoundError):
        return "unsupported_model"
    if isinstance(error, anthropic.APIStatusError):
        billing = any(word in text for word in (
            "insufficient_quota", "no credits", "credit balance", "insufficient credits",
            "exceeded your current quota", "billing", "purchase credits"))
        if billing:
            return "no_credits"
        if isinstance(error, anthropic.RateLimitError):
            return "rate_limit"
    if isinstance(error, anthropic.APITimeoutError):
        return "timeout"
    if isinstance(error, anthropic.APIConnectionError):
        return "network"
    if isinstance(error, anthropic.APIStatusError):
        if error.status_code == 404 or "deprecated" in text:
            return "unsupported_model"
        if error.status_code >= 500:
            return "network"
    return None


def friendly(error: BaseException) -> str:
    """One short, key-free sentence for a person."""
    kind = classify(error)
    return MESSAGES.get(kind) or f"{type(error).__name__}: {redact(error)[:200]}"


def _delay(attempt: int) -> float:
    return min(1.0 * 2 ** attempt, 8.0)


def retry_sync(call, retries: int):
    """Bounded retries for TEMPORARY errors only. Billing / key / model errors stop at once."""
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as error:
            kind = classify(error)
            if kind is None or kind in PERMANENT or attempt == retries:
                raise
            time.sleep(_delay(attempt))


async def retry_async(call, retries: int):
    for attempt in range(retries + 1):
        try:
            return await call()
        except Exception as error:
            kind = classify(error)
            if kind is None or kind in PERMANENT or attempt == retries:
                raise
            await asyncio.sleep(_delay(attempt))


# ---------- models ----------
def _key(settings: Settings) -> str:
    key = settings.anthropic_api_key.get_secret_value()
    if not key:
        raise MissingApiKeyError("ANTHROPIC_API_KEY is empty. Add it to your local .env file.")
    return key


def build_llm(settings: Settings):
    if settings.llm_provider != "anthropic":
        raise ValueError("Only LLM_PROVIDER=anthropic is supported; check .env and terminal variables.")
    key = _key(settings)
    from llama_index.llms.anthropic import Anthropic
    # The provider must not serialize its API key in dumps or tracing attributes.
    from pydantic import Field

    class SafeAnthropic(Anthropic):
        api_key: str | None = Field(default=None, exclude=True, repr=False)

        @property
        def metadata(self):
            # The provider registry can lag behind the API's newest model release.
            if self.model == "claude-haiku-5-5":
                from llama_index.core.llms import LLMMetadata
                return LLMMetadata(context_window=1_000_000, num_output=self.max_tokens,
                                   is_chat_model=True, is_function_calling_model=True,
                                   model_name=self.model)
            return super().metadata

        def _get_all_kwargs(self, **kwargs):
            result = super()._get_all_kwargs(**kwargs)
            if self.model == "claude-haiku-5-5":
                # Haiku 5.5 does not accept non-default sampling controls.
                for name in ("temperature", "top_p", "top_k"):
                    result.pop(name, None)
            return result

        async def astructured_predict(self, output_cls, prompt, llm_kwargs=None, **prompt_args):
            # A forced schema-only tool call through the instrumented chat API.
            # This avoids untraced native parse calls and their larger default output cap.
            name = output_cls.__name__
            options = dict(llm_kwargs or {})
            options.update(tools=[{"name": name, "description": "Return the requested structured data.",
                                   "input_schema": output_cls.model_json_schema()}],
                           tool_choice={"type": "tool", "name": name, "disable_parallel_tool_use": True},
                           max_tokens=self.max_tokens)
            reply = await self.achat(prompt.format_messages(**prompt_args), **options)
            calls = self.get_tool_calls_from_response(reply)
            if len(calls) != 1 or calls[0].tool_name != name:
                raise ValueError("Expected exactly one structured tool result")
            return output_cls.model_validate(calls[0].tool_kwargs)

    return SafeAnthropic(model=settings.llm_model, api_key=key,
                         max_tokens=settings.max_output_tokens,
                         timeout=settings.llm_timeout, max_retries=0)


def build_embedding_model(settings: Settings):
    if settings.embedding_provider != "huggingface":
        raise ValueError("Only EMBEDDING_PROVIDER=huggingface is supported.")
    # Lazy import: /health and offline mock tests must not load model weights.
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(
        model_name=settings.embedding_model, device=settings.embedding_device,
        max_length=settings.embedding_max_tokens, normalize=settings.embedding_normalize,
        query_instruction=settings.embedding_query_instruction, text_instruction="",
        trust_remote_code=False, revision=settings.embedding_revision,
        local_files_only=settings.embedding_local_only, embed_batch_size=16,
    )


@lru_cache
def get_llm():
    return build_llm(get_settings())


@lru_cache
def get_embedding_model():
    return build_embedding_model(get_settings())


@lru_cache
def get_tokenizer():
    from transformers import AutoTokenizer
    settings = get_settings()
    return AutoTokenizer.from_pretrained(settings.embedding_model,
        revision=settings.embedding_revision, trust_remote_code=False,
        local_files_only=settings.embedding_local_only)


# ---------- LLM helpers used by every node ----------
async def ask_structured(llm, output_cls, template: str, **variables):
    """LLM call that must return a validated Pydantic object. One retry for invalid output;
    Anthropic errors follow the retry rules above."""
    from llama_index.core.prompts import PromptTemplate

    retries = get_settings().llm_max_retries
    last_error = None
    for _ in range(2):
        try:
            return await retry_async(
                lambda: llm.astructured_predict(output_cls, PromptTemplate(template), **variables),
                retries)
        except (ValueError, TypeError) as error:  # includes pydantic ValidationError
            if classify(error):
                raise
            last_error = error
    raise StructuredOutputError(redact(f"Invalid structured output: {last_error}"))


async def ask_text(llm, system: str, user: str) -> str:
    from llama_index.core.llms import ChatMessage

    messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
    reply = await retry_async(lambda: llm.achat(messages), get_settings().llm_max_retries)
    return (reply.message.content or "").strip()


# ---------- check ----------
def check_local() -> int:
    settings = get_settings()
    try:
        from math import isfinite
        model = get_embedding_model()
        for vector in (model.get_text_embedding("hello"), model.get_query_embedding("hello")):
            if len(vector) != settings.embedding_dimensions or not all(map(isfinite, vector)):
                raise ValueError("Unexpected embedding dimensions or invalid values")
        print(f"Local embeddings    : OK ({settings.embedding_dimensions} dimensions; $0 API cost)")
        return 0
    except Exception as error:
        print(f"Local embeddings    : FAILED - {friendly(error)}")
        return 1


def check() -> int:
    """Check independently: synthetic Claude call and local embeddings."""
    settings = get_settings()
    print(f"Anthropic API key configured : {settings.has_api_key}")
    print(f"LLM / embeddings   : {settings.llm_model} / {settings.embedding_model}")
    status = 0
    try:
        client = anthropic.Anthropic(api_key=_key(settings), max_retries=0, timeout=15)
        ids = {m.id for m in client.models.list()}
        print(f"Model listing      : {settings.llm_model} is {'available' if settings.llm_model in ids else 'NOT in the list'}")
        if settings.llm_model not in ids:
            print("Accessible Claude models: " + ", ".join(sorted(ids)))
            raise ValueError("Select an available low-cost model and update its pricing in .env.")
        llm = get_llm()
        from llama_index.core.llms import ChatMessage
        response = llm.chat([ChatMessage(role="user", content="Reply with the single word: ok")])
        if not response.message.content:
            raise ValueError("Claude returned no text")
        print("Claude generation  : OK")
    except Exception as error:
        print(f"Claude generation  : FAILED - {friendly(error)}")
        status = 1
    return max(status, check_local())


if __name__ == "__main__":
    if "--local" in sys.argv:
        sys.exit(check_local())
    if "--check" in sys.argv:
        sys.exit(check())
    print("Use --check for Claude + BGE or --local for local embeddings only.")
