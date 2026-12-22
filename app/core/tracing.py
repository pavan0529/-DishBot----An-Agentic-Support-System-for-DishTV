"""Arize Phoenix tracing (OpenInference). Off unless PHOENIX_ENABLED=true.

Start Phoenix in a second terminal:   uvx --from arize-phoenix phoenix serve
Then open http://localhost:6006. Traces show the Supervisor span (`supervisor.route`,
with the chosen intent) and every LLM, embedding and retrieval call under it.
The API key is never part of a span.
"""
import logging
import socket
from urllib.parse import urlparse

from app.core.config import Settings

logger = logging.getLogger("dishbot")


def instrument(tracer_provider) -> None:
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider, skip_dep_check=True)


def collector_reachable(endpoint: str) -> bool:
    url = urlparse(endpoint)
    if url.scheme not in ("http", "https") or not url.hostname:
        return False
    try:
        with socket.create_connection((url.hostname, url.port or (443 if url.scheme == "https" else 80)), timeout=1):
            return True
    except OSError:
        return False


def setup_tracing(settings: Settings) -> bool:
    """Returns True when tracing is on. A tracing problem never stops the app."""
    if not settings.phoenix_enabled:
        return False
    try:
        if not collector_reachable(settings.phoenix_collector_endpoint):
            logger.warning("Phoenix collector is unavailable. Start Phoenix, then restart DishBot to enable tracing.")
            return False
        from phoenix.otel import register

        provider = register(
            project_name=settings.phoenix_project_name,
            endpoint=settings.phoenix_collector_endpoint.rstrip("/") + "/v1/traces",
            auto_instrument=False, batch=True, verbose=False)
        instrument(provider)
        return True
    except Exception as error:
        logger.warning("Phoenix tracing could not start: %s", type(error).__name__)
        return False
