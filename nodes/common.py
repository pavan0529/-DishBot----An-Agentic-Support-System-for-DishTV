"""Small helpers shared by the nodes."""
import asyncio
import re
from dataclasses import dataclass
from typing import Any

from config import Settings
from models import ConversationState, RetrievedChunk

YES = {"yes", "y", "yep", "yeah", "yes please", "approve", "i approve", "approved",
       "confirm", "confirmed", "yes confirm", "yes i approve", "yes approve"}
NO = {"no", "n", "nope", "cancel", "stop", "no thanks", "no thank you", "reject",
      "decline", "never mind", "nevermind", "dont", "do not", "do not approve", "i do not approve"}


@dataclass
class Deps:
    """Everything the nodes need, created once in app.py. Tests pass fakes."""

    settings: Settings
    llm: Any
    repo: Any
    retriever: Any


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("'", "")).strip()


def is_yes(text: str) -> bool:
    return normalize(text) in YES


def is_no(text: str) -> bool:
    return normalize(text) in NO


async def arun(function, *args, **kwargs):
    """Run a blocking call (MongoDB, vector search) without blocking the event loop."""
    return await asyncio.to_thread(function, *args, **kwargs)


def history_text(state: ConversationState, limit: int = 6) -> str:
    turns = state.conversation_history[-limit:]
    return "\n".join(f"{t.role}: {t.content}" for t in turns) or "(no earlier messages)"


def merge_sources(chunks: list[RetrievedChunk]) -> str | None:
    """One source string covering EVERY chunk used: URLs once each, and all PDF pages
    per file, e.g. 'techchefz_chatbot_content.pdf (pages 1-3, 6)'."""
    urls: list[str] = []
    pages: dict[str, set[int]] = {}
    for chunk in chunks:
        meta = chunk.metadata
        if meta.get("source_url"):
            if meta["source_url"] not in urls:
                urls.append(meta["source_url"])
        elif meta.get("source_file"):
            start = int(meta.get("page_start", 0))
            end = int(meta.get("page_end", start))
            pages.setdefault(meta["source_file"], set()).update(range(start, end + 1))
        elif chunk.source not in urls:
            urls.append(chunk.source)
    parts = urls[:]
    for file, numbers in pages.items():
        parts.append(f"{file} (pages {_ranges(sorted(numbers))})")
    return "; ".join(parts) or None


def _ranges(numbers: list[int]) -> str:
    groups, start, previous = [], None, None
    for n in numbers:
        if start is None:
            start = previous = n
        elif n == previous + 1:
            previous = n
        else:
            groups.append((start, previous))
            start = previous = n
    if start is not None:
        groups.append((start, previous))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in groups)
