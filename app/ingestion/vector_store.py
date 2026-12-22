"""Persist and load one LlamaIndex vector index per knowledge base."""
import shutil
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from app.core.config import Settings
from app.schemas.models import IndexManifest

MANIFEST = "manifest.json"
COMPATIBILITY_FIELDS = (
    "embedding_provider", "embedding_model", "embedding_dimensions",
    "chunk_size", "chunk_overlap", "embedding_revision",
    "embedding_normalize", "embedding_query_instruction",
)


class IndexNotFoundError(RuntimeError):
    pass


class IndexIncompatibleError(RuntimeError):
    pass


def index_dir(settings: Settings, kb: str) -> Path:
    return settings.storage_dir / kb


def read_manifest(settings: Settings, kb: str) -> IndexManifest | None:
    path = index_dir(settings, kb) / MANIFEST
    if not path.exists():
        return None
    return IndexManifest.model_validate_json(path.read_text("utf-8"))


def incompatibilities(manifest: IndexManifest, settings: Settings) -> list[str]:
    return [
        f"{name}: index={getattr(manifest, name)!r}, config={getattr(settings, name)!r}"
        for name in COMPATIBILITY_FIELDS
        if getattr(manifest, name) != getattr(settings, name)
    ]


def save_index(nodes: list[BaseNode], embed_model, manifest: IndexManifest,
               settings: Settings) -> int:
    """Write to a temporary folder first, so a failed run keeps the old index."""
    target = index_dir(settings, manifest.knowledge_base)
    temporary = target.with_name(target.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)

    # The nodes already carry embeddings, so LlamaIndex does not embed them again.
    index = VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(),
                             embed_model=embed_model)
    index.storage_context.persist(persist_dir=str(temporary))
    (temporary / MANIFEST).write_text(manifest.model_dump_json(indent=2), "utf-8")

    # Validate the staged index before moving the old one. Keep a recoverable backup
    # even if the model name is unchanged but the source or configuration changed.
    staged = StorageContext.from_defaults(persist_dir=str(temporary))
    count = len(staged.vector_store.data.embedding_dict)
    if count != manifest.chunks:
        raise ValueError(f"Staged index has {count} vectors; expected {manifest.chunks}")
    backup = backup_old_index(settings, manifest, target)
    try:
        shutil.rmtree(target, ignore_errors=True)
        temporary.rename(target)
    except Exception:
        if backup is not None and not target.exists():
            shutil.copytree(backup, target)
        raise
    return count


def backup_old_index(settings: Settings, new: IndexManifest, target: Path) -> Path | None:
    """An index built with a different embedding model is copied to storage/backup first."""
    old = read_manifest(settings, new.knowledge_base)
    if not target.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    label = old.embedding_model.replace("/", "_") if old else "unidentified"
    destination = settings.storage_dir / "backup" / f"{new.knowledge_base}-{label}-{stamp}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(target, destination)
    return destination


def count_vectors(settings: Settings, kb: str) -> int:
    context = StorageContext.from_defaults(persist_dir=str(index_dir(settings, kb)))
    return len(context.vector_store.data.embedding_dict)


def load_index(settings: Settings, kb: str, embed_model) -> VectorStoreIndex:
    manifest = read_manifest(settings, kb)
    if manifest is None:
        raise IndexNotFoundError(
            f"No '{kb}' index. Run: uv run python -m app.ingestion.pipeline")
    problems = incompatibilities(manifest, settings)
    if problems:
        raise IndexIncompatibleError(
            f"The '{kb}' index was built differently ({'; '.join(problems)}). "
            "Run: uv run python -m app.ingestion.pipeline --rebuild")
    context = StorageContext.from_defaults(persist_dir=str(index_dir(settings, kb)))
    return load_index_from_storage(context, embed_model=embed_model)
