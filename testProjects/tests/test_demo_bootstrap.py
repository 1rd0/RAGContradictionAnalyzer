from app.ingest.bootstrap import bootstrap_demo_dataset
from app.rag.store import VectorStore


def test_bootstrap_demo_dataset_loads_documents(tmp_path) -> None:
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="demo_bootstrap_test",
    )
    report = bootstrap_demo_dataset(
        store=store,
        manifest_path="data/demo/manifest.json",
        on_empty_only=False,
        force=True,
    )

    assert report["documents_total"] >= 6
    assert report["documents_loaded"] >= 6
    assert report["chunks_loaded"] > 0
    assert store.count() > 0


def test_bootstrap_skips_when_store_not_empty(tmp_path) -> None:
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="demo_bootstrap_skip_test",
    )
    bootstrap_demo_dataset(
        store=store,
        manifest_path="data/demo/manifest.json",
        on_empty_only=False,
        force=True,
    )
    report = bootstrap_demo_dataset(
        store=store,
        manifest_path="data/demo/manifest.json",
        on_empty_only=True,
        force=False,
    )

    assert report["status"] == "skipped"
    assert report["skip_reason"] == "store_not_empty"
