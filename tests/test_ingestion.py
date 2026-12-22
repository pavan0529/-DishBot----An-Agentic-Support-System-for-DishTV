import json

import mongomock
import pytest
from llama_index.core.schema import MetadataMode

from conftest import WordHashEmbedding
from conftest import WordTokenizer as RegexTokenizer
from app.ingestion import loaders
from app.ingestion.pipeline import build_splitter, check_token_limit, ingest
from app.ingestion.seed_data import seed
from app.ingestion.vector_store import IndexIncompatibleError, IndexNotFoundError, load_index


def test_dishtv_records_are_valid_and_keep_metadata():
    result = loaders.load_dishtv()
    assert result.valid_records == len(result.documents) == 42  # 41 provided + 1 added
    first = result.documents[0]
    assert first.node_id == "dish_001"
    for key in ("category", "question", "answer", "source_url", "source_type",
                "extracted_on", "requires_live_verification", "knowledge_base"):
        assert key in first.metadata


def test_txt_file_is_the_same_data_as_json():
    text = loaders.DISHTV_TXT.read_text("utf-8")
    for doc in loaders.load_dishtv(loaders.DISHTV_JSON).documents:
        assert doc.metadata["question"] in text and doc.metadata["answer"] in text


def test_exact_duplicates_are_removed(tmp_path):
    rows = json.loads(loaders.DISHTV_JSON.read_text("utf-8"))[:2]
    path = tmp_path / "faq.json"
    path.write_text(json.dumps(rows + [rows[0]]), "utf-8")
    result = loaders.load_dishtv(path)
    assert (len(result.documents), result.duplicates_removed) == (2, 1)


def test_techchefz_extraction(tmp_path):
    result = loaders.load_techchefz(txt_path=tmp_path / "t.txt")
    text = "\n".join(d.text for d in result.documents)
    assert result.pdf_pages == 21
    assert "Sector 126, Noida" in text and "sales@techchefz.com" in text
    assert "Ongoing Support & Scaling" in text
    # Sample questions and call-to-action prompts must not become "facts".
    assert "Would you like to schedule a consultation" not in text
    assert "What types of businesses do you work with" not in text


def test_chunks_fit_the_embedding_model(settings):
    tokenizer = RegexTokenizer()
    documents = loaders.load_dishtv().documents
    nodes = build_splitter(settings, tokenizer)(documents)
    assert len(nodes) == 42  # every short FAQ stays whole
    assert check_token_limit(nodes, tokenizer, 512) <= 512
    assert "source_url" not in nodes[0].get_content(MetadataMode.EMBED)
    with pytest.raises(ValueError):
        check_token_limit(nodes, tokenizer, 5)


def test_pipeline_persists_and_does_not_embed_twice(indexed, settings, embed_model):
    for report in indexed:
        assert report["status"] == "success"
        assert report["chunks_created"] == report["embeddings_generated"] == report["vectors_stored"]
        assert report["embedding_dimensions"] == 384
    again = ingest("dishtv", settings, embed_model, RegexTokenizer())
    assert again["status"].startswith("skipped") and again["embeddings_generated"] == 0


def test_incompatible_or_missing_index_is_rejected(indexed, settings, embed_model, tmp_path):
    changed = settings.model_copy(update={"embedding_model": "another/model"})
    with pytest.raises(IndexIncompatibleError):
        load_index(changed, "dishtv", embed_model)
    empty = settings.model_copy(update={"vector_store_path": str(tmp_path / "none")})
    with pytest.raises(IndexNotFoundError):
        load_index(empty, "dishtv", embed_model)


def test_changing_only_the_llm_keeps_the_index(indexed, settings, embed_model):
    changed = settings.model_copy(update={"llm_model": "another/llm"})
    load_index(changed, "dishtv", embed_model)


def test_seeding_is_idempotent():
    db = mongomock.MongoClient()["dishbot"]
    first, second = seed(db), seed(db)
    assert first == second
    assert first["products"] == 3 and first["recharge_transactions"] == 6
    assert first["blocked_products"] == []


def test_old_cloud_index_is_backed_up_then_replaced(indexed, settings, embed_model):
    from app.ingestion.vector_store import read_manifest

    manifest = read_manifest(settings, "dishtv")
    old = manifest.model_copy(update={"embedding_model": "text-embedding-3-small",
                                      "embedding_dimensions": 1536, "embedding_provider": "openai"})
    (settings.storage_dir / "dishtv" / "manifest.json").write_text(old.model_dump_json(), "utf-8")
    with pytest.raises(IndexIncompatibleError):  # the old cloud index is rejected
        load_index(settings, "dishtv", embed_model)
    report = ingest("dishtv", settings, embed_model, RegexTokenizer())
    assert report["status"] == "success"
    backups = list((settings.storage_dir / "backup").glob("dishtv-text-embedding-3-small-*"))
    assert len(backups) == 1 and (backups[0] / "manifest.json").exists()
    load_index(settings, "dishtv", embed_model)  # the new index is usable


def test_optional_local_build_cancellation_preserves_no_embedding(settings, embed_model):
    class Boom(WordHashEmbedding):
        def _get_text_embedding(self, text):
            raise AssertionError("text was sent without confirmation")

    report = ingest("dishtv", settings, Boom(model_name="boom"), RegexTokenizer(),
                    confirm=lambda kb, chunks, tokens: False)
    assert report["status"].startswith("cancelled") and report["embeddings_generated"] == 0

