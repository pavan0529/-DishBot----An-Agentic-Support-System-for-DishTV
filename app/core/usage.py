"""Anthropic-reported usage and estimated API cost. Local embeddings are free.
The budget is a warning threshold, not a provider billing cap.
"""
import logging
from contextvars import ContextVar

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events.embedding import EmbeddingEndEvent
from llama_index.core.instrumentation.events.llm import LLMChatEndEvent, LLMCompletionEndEvent

from app.core.config import get_settings

logger = logging.getLogger("dishbot")
current_worker: ContextVar[str] = ContextVar("current_worker", default="unassigned")
_request: ContextVar[dict | None] = ContextVar("request_usage", default=None)
TOTAL: dict = {"calls": 0, "input": 0, "cached": 0, "output": 0, "cache_creation": 0,
               "embedding_tokens": 0, "cost_usd": 0.0}
_warned = False


def start_request() -> dict:
    """Begin collecting usage for one /chat request."""
    usage = {"calls": [], "cost_usd": 0.0}
    _request.set(usage)
    return usage


def _read(obj, name, default=0):
    value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    return default if value is None else value


def llm_cost(input_tokens: int, cached: int, output: int, cache_creation: int = 0,
             cache_creation_1h: int = 0) -> float:
    """Anthropic input_tokens exclude cache reads and writes; don't subtract them."""
    s = get_settings()
    return (input_tokens * s.llm_input_price + cached * s.llm_cached_price
            + output * s.llm_output_price
            + (cache_creation - cache_creation_1h) * s.llm_cache_write_price
            + cache_creation_1h * s.llm_cache_write_1h_price) / 1_000_000


def record(entry: dict) -> None:
    global _warned
    for key, total_key in (("input", "input"), ("cached", "cached"), ("output", "output"),
                           ("cache_creation", "cache_creation"), ("embedding_tokens", "embedding_tokens")):
        TOTAL[total_key] += entry.get(key, 0)
    TOTAL["calls"] += 1
    TOTAL["cost_usd"] += entry["cost_usd"]
    current = _request.get()
    if current is not None:
        current["calls"].append(entry)
        current["cost_usd"] += entry["cost_usd"]
    if TOTAL["cost_usd"] > get_settings().live_test_budget_usd and not _warned:
        _warned = True
        logger.warning("Estimated Anthropic spend passed the $%.2f test budget.",
                       get_settings().live_test_budget_usd)


class UsageHandler(BaseEventHandler):
    @classmethod
    def class_name(cls) -> str:
        return "UsageHandler"

    def handle(self, event, **kwargs) -> None:
        try:
            if isinstance(event, (LLMChatEndEvent, LLMCompletionEndEvent)):
                usage = _read(getattr(event.response, "raw", None) or {}, "usage", None)
                if usage is None:
                    return
                prompt = _read(usage, "input_tokens")
                completion = _read(usage, "output_tokens")
                cached = _read(usage, "cache_read_input_tokens")
                creation = _read(usage, "cache_creation_input_tokens")
                creation_1h = _read(_read(usage, "cache_creation", {}), "ephemeral_1h_input_tokens")
                record({"kind": "llm", "worker": current_worker.get(),
                        "model": get_settings().llm_model, "input": prompt, "cached": cached,
                        "output": completion, "cache_creation": creation,
                        "cost_usd": llm_cost(prompt, cached, completion, creation, creation_1h)})
            elif isinstance(event, EmbeddingEndEvent):
                # Approximate local workload without loading another model in the event handler.
                tokens = sum(len(text.split()) for text in event.chunks)
                record({"kind": "embedding", "worker": current_worker.get(),
                        "model": get_settings().embedding_model, "embedding_tokens": tokens,
                        "estimated": True,
                        "cost_usd": 0.0})
        except Exception:  # usage tracking must never break a chat
            logger.debug("usage tracking skipped", exc_info=True)


_installed = False


def install() -> None:
    global _installed
    if not _installed:
        get_dispatcher().add_event_handler(UsageHandler())
        _installed = True


def estimate_embedding_cost(tokens: int) -> float:
    return 0.0
