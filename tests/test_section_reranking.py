"""Regression tests for metadata-aware reranking without a real model or network."""
from types import SimpleNamespace

from app.agents.retrieval import Retriever


def _hit(name, score, section, text, kb="techchefz"):
    metadata = {"section": section, "source_file": "fixture.pdf", "page_start": 1,
                "page_end": 1}
    if kb == "dishtv":
        metadata = {"source_url": "https://example.com/fixture"}
    node = SimpleNamespace(node_id=name, metadata=metadata, get_content=lambda: text)
    return SimpleNamespace(node=node, score=score)


def _retriever(hits_by_kb):
    retriever = Retriever(SimpleNamespace(similarity_top_k=3), lambda: None)
    calls = []

    def index(kb):
        def as_retriever(similarity_top_k):
            calls.append((kb, similarity_top_k))
            return SimpleNamespace(retrieve=lambda query: hits_by_kb[kb][:similarity_top_k])
        return SimpleNamespace(as_retriever=as_retriever)

    retriever._index = index
    return retriever, calls


def _company_hits():
    return [
        _hit("accelerators", .7587, "TechChefz Digital - Solution Accelerators", "Accelerators"),
        _hit("overview", .7486, "TechChefz Digital - Company Overview", "About the company"),
        _hit("core", .7168, "TechChefz Digital - Core Services and Solutions", "Core services"),
        _hit("ai", .69, "TechChefz Digital - AI and Automation Services", "Generative AI"),
        _hit("cloud", .65, "TechChefz Digital - Cloud Migration", "Cloud Migration"),
    ]


def test_specific_section_outside_top3_is_recovered():
    retriever, calls = _retriever({"techchefz": _company_hits()})
    chunks = retriever.retrieve("Does TechChefz provide AI and automation services?", ["techchefz"])
    assert calls[0][1] > 3
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "ai"
    assert chunks[0].score == .69  # raw similarity remains accurate


def test_reranking_is_not_hardcoded_to_ai():
    retriever, _ = _retriever({"techchefz": _company_hits()})
    chunks = retriever.retrieve("Does TechChefz offer cloud migration?", ["techchefz"])
    assert chunks[0].chunk_id == "cloud"


def test_general_question_preserves_semantic_order():
    retriever, calls = _retriever({"techchefz": _company_hits()})
    chunks = retriever.retrieve("What services does TechChefz Digital offer?", ["techchefz"])
    assert [c.chunk_id for c in chunks] == ["accelerators", "overview", "core"]
    assert calls == [("techchefz", 3)]


def test_exact_error_code_retains_priority():
    hits = [_hit("201", .9, "", "Question: Error 201", "dishtv"),
            _hit("301", .7, "", "Question: Error 301", "dishtv")]
    retriever, _ = _retriever({"dishtv": hits, "techchefz": _company_hits()})
    chunks = retriever.retrieve("What is DishTV error 301?", ["dishtv", "techchefz"])
    assert len(chunks) == 3 and chunks[0].chunk_id == "301"
