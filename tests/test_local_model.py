"""Opt-in tests using real BGE weights. No Claude API calls."""
import os
import pytest

pytestmark = [pytest.mark.local_model, pytest.mark.skipif(
    os.getenv("RUN_LOCAL_MODEL_TESTS") != "1", reason="set RUN_LOCAL_MODEL_TESTS=1")]


def test_real_local_embedding_dimensions():
    from app.core.model_provider import check_local
    assert check_local() == 0


def test_real_retrieval_check_top3():
    from app.ingestion.retrieval_check import run_check
    assert run_check()
