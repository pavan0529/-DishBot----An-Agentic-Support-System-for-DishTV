"""Retrieval and grounded-answer tests ported from the old Phase 1 test_workflow.py
(which used the removed FakeLLM / RAGWorkflow) and adapted to the current code."""
from app.agents.nodes import NOT_FOUND, VERIFY_NOTE, answer_from_chunks


def test_retrieval_returns_top3_and_best_chunk_first(retriever):
    chunks = retriever.retrieve(
        "signal not found, check the antenna connection during heavy rain", ["dishtv"])
    assert len(chunks) == 3 and chunks[0].metadata["record_id"] == "dish_024"


def test_exact_error_code_is_ranked_first(retriever):
    for code, record in (("301", "dish_024"), ("201", "dish_027")):
        chunks = retriever.retrieve(f"What is DishTV error {code}?", ["dishtv", "techchefz"])
        assert chunks[0].metadata["record_id"] == record and len(chunks) == 3


async def test_answer_has_a_source_and_the_context_reaches_the_llm(retriever, llm):
    chunks = retriever.retrieve("What is error 301?", ["dishtv"])
    answer, source = await answer_from_chunks(llm, "What is error 301?", chunks)
    assert answer == "Grounded answer." and source.startswith("https://www.dishtv.in/")
    assert llm.calls == ["rag"]


async def test_live_verification_note_is_added_for_changeable_facts(retriever, llm):
    chunks = retriever.retrieve("VZY Kannada Starter Pack", ["dishtv"])
    llm.rag_used = [1, 2, 3]
    answer, _ = await answer_from_chunks(llm, "q", chunks)
    assert VERIFY_NOTE in answer


async def test_no_chunks_or_not_found_answer_gives_no_source(retriever, llm):
    assert await answer_from_chunks(llm, "q", []) == (NOT_FOUND, None)
    assert llm.calls == []  # nothing retrieved: no LLM call is wasted
