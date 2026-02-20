from __future__ import annotations

import hashlib
import os
import uuid
from typing import Any


class VectorStore:
    """Chroma-backed vector store with in-memory fallback."""

    def __init__(
        self,
        persist_dir: str = "storage/chroma",
        collection_name: str = "rag_docs",
        embedding_model: str = "default",
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model

        self.backend = "memory"
        self.ok = False
        self.last_error: str | None = None
        self.degraded_reason: str | None = None
        self._docs: list[dict[str, Any]] = []

        self._client: Any | None = None
        self._collection: Any | None = None

        os.makedirs(self.persist_dir, exist_ok=True)
        self._init_chroma()

    def _mark_healthy(self) -> None:
        self.ok = True
        self.last_error = None
        self.degraded_reason = None

    def _mark_degraded(self, reason: str, error: Exception | str | None = None) -> None:
        self.ok = False
        self.degraded_reason = reason
        if error is None:
            self.last_error = None
            return
        self.last_error = str(error).strip() or repr(error)

    def _fallback_to_memory(self, reason: str, error: Exception | str | None = None) -> None:
        self._client = None
        self._collection = None
        self.backend = "memory"
        self._mark_degraded(reason=reason, error=error)

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "reason": self.degraded_reason,
            "last_error": self.last_error,
        }

    def _init_chroma(self) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.PersistentClient(path=self.persist_dir)

            if self.embedding_model.lower() == "default":
                embedding_fn = embedding_functions.DefaultEmbeddingFunction()
            else:
                embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self.embedding_model
                )

            collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

            self._client = client
            self._collection = collection
            self.backend = "chroma"
            self._mark_healthy()
        except Exception as exc:
            self._fallback_to_memory(reason="chroma_init_failed", error=exc)

    def _sanitize_metadata(self, metadata: dict[str, Any], chunk_id: int) -> dict[str, Any]:
        prepared: dict[str, Any] = {"chunk_id": chunk_id}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                prepared[key] = value
            else:
                prepared[key] = str(value)
        return prepared

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

    @staticmethod
    def _normalize_source_id(raw_source_id: Any) -> str:
        source_id = str(raw_source_id or "").strip()
        return source_id or "source"

    @staticmethod
    def _flatten(values: Any) -> list[Any]:
        if values is None:
            return []
        if isinstance(values, list):
            if values and isinstance(values[0], list):
                output: list[Any] = []
                for item in values:
                    if isinstance(item, list):
                        output.extend(item)
                    else:
                        output.append(item)
                return output
            return values
        return [values]

    def _memory_source_hashes(self, source_id: str) -> set[str]:
        hashes: set[str] = set()
        for doc in self._docs:
            meta = doc.get("metadata", {}) or {}
            if str(meta.get("source_id", "")).strip() != source_id:
                continue
            chunk_hash = str(meta.get("chunk_hash", "")).strip()
            if chunk_hash:
                hashes.add(chunk_hash)
                continue
            text = str(doc.get("text", "")).strip()
            if text:
                hashes.add(self._hash_text(text))
        return hashes

    def _source_hashes(self, source_id: str) -> set[str]:
        if self._collection is not None:
            try:
                rows = self._collection.get(where={"source_id": source_id}, include=["metadatas"])
                metadatas = self._flatten(rows.get("metadatas"))
                hashes: set[str] = set()
                for meta in metadatas:
                    if not isinstance(meta, dict):
                        continue
                    chunk_hash = str(meta.get("chunk_hash", "")).strip()
                    if chunk_hash:
                        hashes.add(chunk_hash)
                return hashes
            except Exception as exc:
                self._fallback_to_memory(reason="chroma_get_failed", error=exc)
        return self._memory_source_hashes(source_id)

    def _aggregate_sources(self, metadatas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_source: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            source_id = str(meta.get("source_id", "")).strip()
            if not source_id:
                continue
            if source_id not in by_source:
                by_source[source_id] = {
                    "source_id": source_id,
                    "source_title": str(meta.get("source_title", "")).strip(),
                    "source_url": str(meta.get("source_url", "")).strip(),
                    "source_author": str(meta.get("source_author", "")).strip(),
                    "source_date": str(meta.get("source_date", "")).strip(),
                    "dataset": str(meta.get("dataset", "")).strip(),
                    "file_path": str(meta.get("file_path", "")).strip(),
                    "chunk_count": 0,
                }
            by_source[source_id]["chunk_count"] += 1
        return sorted(by_source.values(), key=lambda item: item["source_id"])

    def list_sources(self) -> list[dict[str, Any]]:
        if self._collection is not None:
            try:
                rows = self._collection.get(include=["metadatas"])
                raw_metas = self._flatten(rows.get("metadatas"))
                metas = [meta for meta in raw_metas if isinstance(meta, dict)]
                return self._aggregate_sources(metas)
            except Exception as exc:
                self._fallback_to_memory(reason="chroma_list_sources_failed", error=exc)

        metas: list[dict[str, Any]] = []
        for doc in self._docs:
            meta = doc.get("metadata", {})
            if isinstance(meta, dict):
                metas.append(meta)
        return self._aggregate_sources(metas)

    def delete_source(self, source_id: str) -> dict[str, Any]:
        normalized = self._normalize_source_id(source_id)
        deleted = 0

        if self._collection is not None:
            try:
                rows = self._collection.get(where={"source_id": normalized}, include=["metadatas"])
                ids = self._flatten(rows.get("ids"))
                deleted = len(ids)
                if deleted:
                    self._collection.delete(where={"source_id": normalized})
                return {
                    "source_id": normalized,
                    "deleted_chunks": deleted,
                    "backend": self.backend,
                }
            except Exception as exc:
                self._fallback_to_memory(reason="chroma_delete_failed", error=exc)

        before = len(self._docs)
        self._docs = [
            doc
            for doc in self._docs
            if str((doc.get("metadata") or {}).get("source_id", "")).strip() != normalized
        ]
        deleted = before - len(self._docs)
        return {
            "source_id": normalized,
            "deleted_chunks": deleted,
            "backend": self.backend,
        }

    def add_documents(
        self,
        texts: list[str],
        metadata: dict[str, Any],
        mode: str = "dedup",
    ) -> dict[str, Any]:
        mode = str(mode or "dedup").strip().lower()
        if mode not in {"append", "dedup", "replace"}:
            raise ValueError("mode must be one of: append, dedup, replace")

        if not texts:
            return {
                "source_id": self._normalize_source_id(metadata.get("source_id")),
                "mode": mode,
                "received_chunks": 0,
                "added_chunks": 0,
                "skipped_empty": 0,
                "skipped_duplicates": 0,
                "deleted_before_add": 0,
                "backend": self.backend,
            }

        source_id = self._normalize_source_id(metadata.get("source_id"))
        deleted_before_add = 0
        if mode == "replace":
            delete_report = self.delete_source(source_id)
            deleted_before_add = int(delete_report.get("deleted_chunks", 0))

        existing_hashes = self._source_hashes(source_id) if mode in {"dedup", "replace"} else set()
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, Any]] = []
        skipped_empty = 0
        skipped_duplicates = 0

        for idx, text in enumerate(texts):
            clean_text = text.strip()
            if not clean_text:
                skipped_empty += 1
                continue

            chunk_hash = self._hash_text(clean_text)
            if mode in {"dedup", "replace"} and chunk_hash in existing_hashes:
                skipped_duplicates += 1
                continue

            doc_id = (
                f"{source_id}-{chunk_hash[:16]}"
                if mode in {"dedup", "replace"}
                else f"{source_id}-{idx}-{uuid.uuid4().hex[:8]}"
            )
            doc_meta = self._sanitize_metadata(metadata, chunk_id=idx)
            doc_meta["source_id"] = source_id
            doc_meta["chunk_hash"] = chunk_hash

            ids.append(doc_id)
            docs.append(clean_text)
            metas.append(doc_meta)
            existing_hashes.add(chunk_hash)

        if not docs:
            return {
                "source_id": source_id,
                "mode": mode,
                "received_chunks": len(texts),
                "added_chunks": 0,
                "skipped_empty": skipped_empty,
                "skipped_duplicates": skipped_duplicates,
                "deleted_before_add": deleted_before_add,
                "backend": self.backend,
            }

        if self._collection is not None:
            try:
                self._collection.add(ids=ids, documents=docs, metadatas=metas)
                return {
                    "source_id": source_id,
                    "mode": mode,
                    "received_chunks": len(texts),
                    "added_chunks": len(docs),
                    "skipped_empty": skipped_empty,
                    "skipped_duplicates": skipped_duplicates,
                    "deleted_before_add": deleted_before_add,
                    "backend": self.backend,
                }
            except Exception as exc:
                # Fallback keeps service available if DB write fails.
                self._fallback_to_memory(reason="chroma_add_failed", error=exc)

        for doc_id, text, meta in zip(ids, docs, metas):
            self._docs.append(
                {
                    "id": doc_id,
                    "text": text,
                    "metadata": meta,
                }
            )
        return {
            "source_id": source_id,
            "mode": mode,
            "received_chunks": len(texts),
            "added_chunks": len(docs),
            "skipped_empty": skipped_empty,
            "skipped_duplicates": skipped_duplicates,
            "deleted_before_add": deleted_before_add,
            "backend": self.backend,
        }

    def _memory_search(self, query: str, k: int) -> list[dict[str, Any]]:
        q_terms = set(query.lower().split())
        scored: list[tuple[float, dict[str, Any]]] = []

        for doc in self._docs:
            d_terms = set(doc["text"].lower().split())
            overlap = len(q_terms.intersection(d_terms))
            score = overlap / max(len(q_terms), 1)
            scored.append((score, doc))

        ranked = sorted(scored, key=lambda item: item[0], reverse=True)
        top = ranked[:k]
        return [
            {
                "id": doc["id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": round(score, 4),
            }
            for score, doc in top
        ]

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if k < 1:
            k = 1

        if self._collection is not None:
            try:
                result = self._collection.query(
                    query_texts=[query],
                    n_results=k,
                    include=["documents", "metadatas", "distances"],
                )
                documents = (result.get("documents") or [[]])[0]
                metadatas = (result.get("metadatas") or [[]])[0]
                distances = (result.get("distances") or [[]])[0]
                ids = (result.get("ids") or [[]])[0]

                output: list[dict[str, Any]] = []
                for idx, doc_text in enumerate(documents):
                    distance = float(distances[idx]) if idx < len(distances) else 1.0
                    score = 1.0 / (1.0 + max(distance, 0.0))
                    output.append(
                        {
                            "id": ids[idx] if idx < len(ids) else f"doc-{idx}",
                            "text": doc_text,
                            "metadata": metadatas[idx] if idx < len(metadatas) else {},
                            "score": round(score, 4),
                        }
                    )
                return output
            except Exception as exc:
                self._fallback_to_memory(reason="chroma_query_failed", error=exc)

        return self._memory_search(query=query, k=k)

    def count(self) -> int:
        if self._collection is not None:
            try:
                return int(self._collection.count())
            except Exception as exc:
                self._fallback_to_memory(reason="chroma_count_failed", error=exc)
        return len(self._docs)
