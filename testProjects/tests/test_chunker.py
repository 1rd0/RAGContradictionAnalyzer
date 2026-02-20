from app.ingest.chunker import chunk_text


def test_chunk_text_returns_chunks() -> None:
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) >= 3
