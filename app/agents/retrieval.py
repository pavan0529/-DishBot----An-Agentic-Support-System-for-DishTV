"""Vector retrieval over the persisted indexes. Never calls the LLM."""
import re
from threading import Lock

from app.core.config import Settings
from app.ingestion.vector_store import load_index
from app.core.model_provider import get_embedding_model
from app.schemas.models import RetrievedChunk


def error_codes(query: str) -> list[str]:
    """Three-digit codes in a question about errors, e.g. "error 301"."""
    return re.findall(r"\b\d{3}\b", query) if "error" in query.lower() else []


# Ignore question framing and generic company words, not specific service terms.
# A title must match at least two informative query terms before it can outrank
# a semantic result. This avoids promoting broad titles for general questions.
_TITLE_STOP_WORDS = frozenset("""
    a an and are as at be by can could did do does for from had has have how i in
    is it me of on or our please provide provides offer offers offered service
    services solution solutions tell that the their them they this to us was
    were what when where which who why will with would you your about techchefz
    digital company business
""".split())


def title_terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _TITLE_STOP_WORDS


def specific_section_match(query_terms: set[str], metadata: dict) -> bool:
    """Prefer a specific section only if its title covers the whole topic."""
    return len(query_terms) >= 2 and query_terms <= title_terms(
        str(metadata.get("section", "")))


def chunk_source(meta: dict) -> str:
    return meta.get("source_url") or (
        f"{meta['source_file']} (pages {meta['page_start']}-{meta['page_end']})")


class Retriever:
    """Loads each index once and keeps it in memory."""

    def __init__(self, settings: Settings, embed_model_getter=get_embedding_model):
        self.settings = settings
        self._get_embed_model = embed_model_getter
        self._indexes: dict = {}
        self._lock = Lock()

    def _index(self, kb: str):
        with self._lock:
            if kb not in self._indexes:
                self._indexes[kb] = load_index(self.settings, kb, self._get_embed_model())
            return self._indexes[kb]

    def retrieve(self, query: str, knowledge_bases: list[str]) -> list[RetrievedChunk]:
        top_k = self.settings.similarity_top_k
        codes = error_codes(query)
        terms = title_terms(query)
        found = []
        for kb in knowledge_bases:
            # The knowledge bases are small. Look beyond top-k for exact error
            # codes and specific TechChefz section titles, then return only top-k.
            # This prevents a good heading from being excluded before reranking.
            candidates = max(100, top_k) if (codes or (
                kb == "techchefz" and len(terms) >= 2)) else top_k
            retriever = self._index(kb).as_retriever(similarity_top_k=candidates)
            for hit in retriever.retrieve(query):
                meta = hit.node.metadata
                found.append(RetrievedChunk(
                    chunk_id=hit.node.node_id, text=hit.node.get_content(),
                    score=float(hit.score or 0.0), knowledge_base=kb,
                    source=chunk_source(meta), metadata=meta))

        # Preserve exact error-code priority. For a specific company-topic query,
        # prefer a matching section title, then rank by the original vector score.
        # The returned score is still the raw vector similarity, not a blended score.
        def rank(chunk: RetrievedChunk) -> tuple[bool, bool, float]:
            exact_code = any(re.search(rf"\b{code}\b", chunk.text) for code in codes)
            exact_section = (not codes and chunk.knowledge_base == "techchefz"
                             and specific_section_match(terms, chunk.metadata))
            return exact_code, exact_section, chunk.score

        return sorted(found, key=rank, reverse=True)[:top_k]
