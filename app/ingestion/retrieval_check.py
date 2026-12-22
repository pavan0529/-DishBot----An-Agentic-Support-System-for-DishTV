"""Top-3 retrieval test with the real embedding model:
    uv run python -m app.ingestion.retrieval_check
"""
import sys

from app.core.config import KNOWLEDGE_BASES, get_settings
from app.agents.retrieval import Retriever

# (question, knowledge base expected on top, text that should be in the top 3)
CASES = [
    ("What services does TechChefz Digital offer?", "techchefz", "Strategy & Digital Transformation"),
    ("Where is TechChefz headquartered?", "techchefz", "Noida"),
    ("Does TechChefz provide AI and automation services?", "techchefz", "Generative AI"),
    ("How can I recharge my DishTV account?", "dishtv", "Instant Recharge"),
    ("What is DishTV error 301?", "dishtv", "Signal not found"),
]


def run_check(retriever: Retriever | None = None) -> bool:
    retriever = retriever or Retriever(get_settings())
    passed = 0
    for question, expected_kb, expected_text in CASES:
        results = retriever.retrieve(question, list(KNOWLEDGE_BASES))
        ok = bool(results) and results[0].knowledge_base == expected_kb and any(
            expected_text in chunk.text for chunk in results)
        passed += ok
        print(f"\n[{'PASS' if ok else 'FAIL'}] {question}")
        for rank, chunk in enumerate(results, start=1):
            preview = " ".join(chunk.text.split())[:220]
            print(f"  {rank}. score={chunk.score:.4f} kb={chunk.knowledge_base} "
                  f"source={chunk.source}\n     {preview}")
    print(f"\nRetrieval check: {passed}/{len(CASES)} passed")
    return passed == len(CASES)


def main() -> int:
    from app.ingestion.vector_store import IndexIncompatibleError, IndexNotFoundError
    from app.core.model_provider import friendly

    try:
        return 0 if run_check() else 1
    except (IndexNotFoundError, IndexIncompatibleError) as error:
        print(f"Retrieval check skipped: {error}")
        return 1
    except Exception as error:
        print(f"Retrieval check stopped: {friendly(error)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
