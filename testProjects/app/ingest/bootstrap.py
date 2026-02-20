from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.ingest.chunker import chunk_text
from app.parsers import extract_text_from_path
from app.rag.store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(raw_path: str, project_root: Path = PROJECT_ROOT) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _load_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not manifest_path.exists() or not manifest_path.is_file():
        return [], f"manifest_not_found: {manifest_path}"

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], f"manifest_parse_failed: {exc}"

    if isinstance(payload, dict):
        docs = payload.get("documents", [])
    elif isinstance(payload, list):
        docs = payload
    else:
        return [], "manifest_invalid_format: expected object with 'documents' or list"

    if not isinstance(docs, list):
        return [], "manifest_invalid_documents: expected list"

    normalized: list[dict[str, Any]] = []
    for item in docs:
        if isinstance(item, dict):
            normalized.append(item)
    return normalized, None


def bootstrap_demo_dataset(
    store: VectorStore,
    manifest_path: str = "data/demo/manifest.json",
    chunk_size: int = 700,
    overlap: int = 100,
    on_empty_only: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    before_count = store.count()
    report: dict[str, Any] = {
        "status": "ok",
        "manifest_path": str(_resolve_project_path(manifest_path)),
        "indexed_docs_before": before_count,
        "indexed_docs_after": before_count,
        "documents_total": 0,
        "documents_loaded": 0,
        "chunks_loaded": 0,
        "loaded_sources": [],
        "errors": [],
        "skipped": False,
        "skip_reason": "",
    }

    if on_empty_only and before_count > 0 and not force:
        report["status"] = "skipped"
        report["skipped"] = True
        report["skip_reason"] = "store_not_empty"
        return report

    manifest_file = _resolve_project_path(manifest_path)
    documents, manifest_error = _load_manifest(manifest_file)
    if manifest_error:
        report["status"] = "error"
        report["errors"].append(manifest_error)
        return report

    report["documents_total"] = len(documents)
    if not documents:
        report["status"] = "skipped"
        report["skipped"] = True
        report["skip_reason"] = "manifest_has_no_documents"
        return report

    for index, item in enumerate(documents):
        file_rel = str(item.get("file", "")).strip()
        source_id = str(item.get("source_id", "")).strip()
        source_title = str(item.get("source_title", "")).strip()
        if not file_rel or not source_id or not source_title:
            report["errors"].append(
                f"document_{index}_invalid: required fields are file/source_id/source_title"
            )
            continue

        file_path = _resolve_project_path(file_rel)
        if not file_path.exists() or not file_path.is_file():
            report["errors"].append(f"document_{index}_file_missing: {file_path}")
            continue

        text = extract_text_from_path(file_path)
        if not text.strip():
            report["errors"].append(f"document_{index}_empty_text: {file_path}")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            report["errors"].append(f"document_{index}_no_chunks: {file_path}")
            continue

        metadata = {
            "source_id": source_id,
            "source_title": source_title,
            "source_url": str(item.get("source_url", "")).strip(),
            "source_author": str(item.get("source_author", "")).strip(),
            "source_date": str(item.get("source_date", "")).strip(),
            "doc_type": str(item.get("doc_type", "")).strip(),
            "authority": str(item.get("authority", "")).strip(),
            "authority_method": str(item.get("authority_method", "")).strip(),
            "dataset": str(item.get("dataset", "demo_ru_v1")).strip() or "demo_ru_v1",
            "file_path": str(file_path),
        }
        write_report = store.add_documents(chunks, metadata=metadata, mode="replace")
        report["documents_loaded"] += 1
        report["chunks_loaded"] += int(write_report.get("added_chunks", 0))
        report["loaded_sources"].append(source_id)

    report["indexed_docs_after"] = store.count()
    if report["documents_loaded"] == 0:
        report["status"] = "error"
    elif report["errors"]:
        report["status"] = "partial"

    return report
