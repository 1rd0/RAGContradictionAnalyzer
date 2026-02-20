from app.rag.store import VectorStore


def _find_source(sources: list[dict], source_id: str) -> dict:
    for item in sources:
        if item.get("source_id") == source_id:
            return item
    raise AssertionError(f"source not found: {source_id}")


def test_source_dedup_append_replace_delete(tmp_path) -> None:
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="source_mgmt_test",
    )

    metadata = {
        "source_id": "src-1",
        "source_title": "Source 1",
    }

    first = store.add_documents(["Claim A", "Claim B"], metadata=metadata, mode="dedup")
    assert first["added_chunks"] == 2
    assert first["skipped_duplicates"] == 0

    second = store.add_documents(["Claim A", "Claim B"], metadata=metadata, mode="dedup")
    assert second["added_chunks"] == 0
    assert second["skipped_duplicates"] == 2

    sources = store.list_sources()
    src = _find_source(sources, "src-1")
    assert src["chunk_count"] == 2

    appended = store.add_documents(["Claim A"], metadata=metadata, mode="append")
    assert appended["added_chunks"] == 1
    sources = store.list_sources()
    src = _find_source(sources, "src-1")
    assert src["chunk_count"] == 3

    replaced = store.add_documents(["Claim C"], metadata=metadata, mode="replace")
    assert replaced["added_chunks"] == 1
    assert replaced["deleted_before_add"] >= 1
    sources = store.list_sources()
    src = _find_source(sources, "src-1")
    assert src["chunk_count"] == 1

    deleted = store.delete_source("src-1")
    assert deleted["deleted_chunks"] == 1
    assert all(item.get("source_id") != "src-1" for item in store.list_sources())


def test_add_documents_rejects_invalid_mode(tmp_path) -> None:
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="source_mgmt_mode_test",
    )
    metadata = {"source_id": "src-2", "source_title": "Source 2"}

    try:
        store.add_documents(["text"], metadata=metadata, mode="invalid")
    except ValueError as exc:
        assert "mode must be one of" in str(exc)
        return

    raise AssertionError("invalid mode must raise ValueError")
