"""Regression checks for the mentor-approved consolidated package layout."""
from pathlib import Path

from app.agents import nodes
from app.core.config import BASE_DIR, Settings
from app.ingestion.loaders import RAW_DIR


def test_root_paths_unchanged():
    root = Path(__file__).resolve().parents[1]
    assert BASE_DIR == root
    assert Settings(_env_file=None, vector_store_path="storage").storage_dir == root / "storage"
    assert RAW_DIR == root / "data" / "raw"
    assert Settings.model_config["env_file"] == root / ".env"


def test_all_worker_implementations_in_one_module():
    expected = (
        nodes.classify_intent, nodes.handle_products, nodes.handle_rag,
        nodes.handle_recharge, nodes.handle_history, nodes.handle_support,
        nodes.handle_general, nodes.handle_troubleshoot,
    )
    assert all(func.__module__ == "app.agents.nodes" for func in expected)
    assert nodes.__file__.endswith("nodes.py")
    assert not (BASE_DIR / "nodes").exists()
