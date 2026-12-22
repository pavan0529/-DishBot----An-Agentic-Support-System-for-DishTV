"""Ingestion command:  uv run python -m app.ingestion.pipeline [--rebuild]

Uses local BGE embeddings only; no external LLM or embedding API is called.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, MetadataMode

from app.core.config import KNOWLEDGE_BASES, Settings, get_settings
from app.ingestion import loaders
from app.ingestion.vector_store import (count_vectors, incompatibilities, index_dir,
                                    read_manifest, save_index)
from app.schemas.models import IndexManifest


def build_splitter(settings: Settings, tokenizer) -> SentenceSplitter:
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        tokenizer=lambda text: tokenizer.encode(text, add_special_tokens=False),
        id_func=lambda i, doc: f"{doc.node_id}::chunk-{i}",  # stable chunk ids
    )


def check_token_limit(nodes, tokenizer, limit: int) -> int:
    """Fail loudly instead of letting the embedding model cut text off silently."""
    longest = 0
    for node in nodes:
        text = node.get_content(metadata_mode=MetadataMode.EMBED)
        length = len(tokenizer.encode(text))
        if length > limit:
            raise ValueError(f"{node.node_id} has {length} tokens (limit {limit})")
        longest = max(longest, length)
    return longest


def fingerprint(documents: list[Document]) -> str:
    payload = [(d.node_id, d.text, d.metadata) for d in documents]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def ingest(kb: str, settings: Settings, embed_model, tokenizer, rebuild: bool = False,
           confirm=None) -> dict:
    """Optional local-build confirmation hook for callers; no data leaves this machine."""
    loaded = loaders.LOADERS[kb]()
    digest = fingerprint(loaded.documents)
    stats = {
        "knowledge_base": kb,
        "files_processed": loaded.files,
        "pdf_pages_processed": loaded.pdf_pages,
        "valid_records": loaded.valid_records,
        "documents_created": len(loaded.documents),
        "duplicates_removed": loaded.duplicates_removed,
        "embedding_model": settings.embedding_model,
        "storage_location": str(index_dir(settings, kb)),
    }

    old = read_manifest(settings, kb)
    if (not rebuild and old and old.source_fingerprint == digest
            and not incompatibilities(old, settings)):
        return stats | {
            "chunks_created": 0, "embeddings_generated": 0,
            "vectors_stored": count_vectors(settings, kb),
            "embedding_dimensions": old.embedding_dimensions,
            "status": "skipped (already up to date; use --rebuild to force)",
        }

    nodes = list(IngestionPipeline(
        transformations=[build_splitter(settings, tokenizer)]).run(documents=loaded.documents))
    if not nodes:
        raise ValueError(f"No chunks were produced for '{kb}'")
    longest = check_token_limit(nodes, tokenizer, settings.embedding_max_tokens)
    total_tokens = sum(len(tokenizer.encode(n.get_content(metadata_mode=MetadataMode.EMBED)))
                       for n in nodes)
    if confirm and not confirm(kb, len(nodes), total_tokens):
        return stats | {"chunks_created": len(nodes), "embeddings_generated": 0,
                        "status": "cancelled (no embeddings generated)"}
    nodes = list(IngestionPipeline(transformations=[embed_model]).run(nodes=nodes))

    from math import isfinite
    if any(not node.embedding or not all(map(isfinite, node.embedding)) for node in nodes):
        raise ValueError("Invalid embedding values")
    dimensions = {len(node.embedding) for node in nodes}
    if dimensions != {settings.embedding_dimensions}:
        raise ValueError(f"Expected {settings.embedding_dimensions} dimensions, got {dimensions}")

    manifest = IndexManifest(
        knowledge_base=kb,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        embedding_revision=settings.embedding_revision,
        embedding_normalize=settings.embedding_normalize,
        embedding_query_instruction=settings.embedding_query_instruction,
        documents=len(loaded.documents),
        chunks=len(nodes),
        source_fingerprint=digest,
        created_at=datetime.now(timezone.utc),
    )
    stored = save_index(nodes, embed_model, manifest, settings)
    return stats | {
        "chunks_created": len(nodes),
        "longest_chunk_tokens": longest,
        "embeddings_generated": sum(node.embedding is not None for node in nodes),
        "vectors_stored": stored,
        "embedding_dimensions": dimensions.pop(),
        "status": "success",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the DishBot vector indexes")
    parser.add_argument("--kb", choices=KNOWLEDGE_BASES, help="only one knowledge base")
    parser.add_argument("--rebuild", action="store_true", help="embed again even if unchanged")
    parser.add_argument("--yes", action="store_true",
                        help="legacy flag; local ingestion does not need upload confirmation")
    parser.add_argument("--skip-check", action="store_true", help="skip retrieval testing")
    parser.add_argument("--debug", action="store_true", help="show full Python errors")
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nCancelled. Completed indexes, if any, remain available.")
        return 130
    except Exception as error:
        if args.debug:
            raise
        from app.core.model_provider import friendly

        print(f"\nIngestion stopped: {friendly(error)}\nPreviously completed indexes are retained; failed builds do not replace an index. "
              "(Use --debug for the technical details.)")
        return 1


def run(args) -> int:
    from app.core.model_provider import get_embedding_model, get_tokenizer
    settings = get_settings()
    embed_model, tokenizer = get_embedding_model(), get_tokenizer()
    print("Building local BGE embeddings (no API key or API charge).")

    kbs = [args.kb] if args.kb else list(KNOWLEDGE_BASES)
    report = []
    for kb in kbs:
        report.append(ingest(kb, settings, embed_model, tokenizer, args.rebuild))
        if report[-1]["status"].startswith("cancelled"):
            break  # the person said no: do not ask again for the next knowledge base
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    (settings.storage_dir / "ingestion_report.json").write_text(
        json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))
    print("Embedding API cost: $0.00")

    finished = all(r["status"] == "success" or r["status"].startswith("skipped") for r in report)
    if not finished:
        print("Ingestion was cancelled or incomplete, so the retrieval check was not run.")
        return 1
    if not args.skip_check and not args.kb:
        from app.ingestion.retrieval_check import run_check

        return 0 if run_check() else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
