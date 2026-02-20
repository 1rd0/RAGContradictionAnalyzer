from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Header, Request, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.ingest.bootstrap import bootstrap_demo_dataset
from app.ingest.chunker import chunk_text
from app.nlp.claims import ClaimExtractor
from app.nlp.contradiction import ContradictionDetector
from app.nlp.relevance import select_relevant_source_ids
from app.nlp.resolver import ConflictResolver
from app.nlp.resolver_settings import ResolverSettingsManager
from app.nlp.scoring import validate_weights
from app.nlp.tuning import normalize_tuning_dataset, tune_weights_grid_search
from app.parsers import extract_text_from_upload
from app.rag.answer import AnswerGenerator
from app.rag.store import VectorStore
from app.utils.lang import resolve_output_language

settings = get_settings()
VALID_INGEST_MODES = {"append", "dedup", "replace"}
VALID_QUERY_MODES = {"full", "rag_baseline", "year_only", "doc_type_only", "no_authority"}

app = FastAPI(title="RAG Contradiction Analyzer", version="0.2.0")

store = VectorStore(
    persist_dir=settings.chroma_persist_dir,
    collection_name=settings.chroma_collection,
    embedding_model=settings.embedding_model,
)
claim_extractor = ClaimExtractor(
    groq_api_key=settings.groq_api_key,
    groq_base_url=settings.groq_base_url,
    model=settings.groq_claims_model,
    max_claims_per_doc=settings.max_claims_per_doc,
)
contradiction_detector = ContradictionDetector(
    groq_api_key=settings.groq_api_key,
    groq_base_url=settings.groq_base_url,
    model=settings.groq_nli_model,
    min_confidence=settings.nli_min_confidence,
    max_pairs=settings.max_nli_pairs,
)
resolver_settings = ResolverSettingsManager(
    weights_file=settings.resolver_weights_file,
    default_weights={
        "w_year": settings.resolver_default_w_year,
        "w_doc_type": settings.resolver_default_w_doc_type,
        "w_authority": settings.resolver_default_w_authority,
    },
    default_delta=settings.resolver_default_delta,
    preferred_source=settings.resolver_weights_source,
)
resolver = ConflictResolver(
    settings_manager=resolver_settings,
    year_half_life=settings.resolver_year_half_life,
)
answer_generator = AnswerGenerator(
    groq_api_key=settings.groq_api_key,
    groq_base_url=settings.groq_base_url,
    model=settings.groq_generation_model,
)
resolver_tune_last_error = ""
demo_bootstrap_report: dict = {
    "status": "not_started",
    "manifest_path": settings.demo_bootstrap_manifest,
    "indexed_docs_before": store.count(),
    "indexed_docs_after": store.count(),
    "documents_total": 0,
    "documents_loaded": 0,
    "chunks_loaded": 0,
    "loaded_sources": [],
    "errors": [],
    "skipped": False,
    "skip_reason": "",
}


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    language: str = Field(default="auto")
    mode: str = Field(default="full")


class ResolverSettingsUpdateRequest(BaseModel):
    w_year: float = Field(ge=0)
    w_doc_type: float = Field(ge=0)
    w_authority: float = Field(ge=0)
    delta: float = Field(ge=0, le=1)


class ResolverTuneJsonRequest(BaseModel):
    dataset: Any
    seed: int = Field(default=42, ge=0)
    dev_ratio: float = Field(default=0.3, gt=0, lt=1)
    step: float = Field(default=0.05, gt=0)
    delta_min: float = Field(default=0.0, ge=0, le=1)
    delta_max: float = Field(default=0.3, ge=0, le=1)
    delta_step: float = Field(default=0.05, gt=0)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_ingest_mode(mode: str) -> str:
    normalized = str(mode or "dedup").strip().lower()
    if normalized not in VALID_INGEST_MODES:
        allowed = ", ".join(sorted(VALID_INGEST_MODES))
        raise HTTPException(status_code=400, detail=f"invalid ingest mode: {mode}. Allowed: {allowed}")
    return normalized


def _normalize_query_mode(mode: str) -> str:
    normalized = str(mode or "full").strip().lower()
    if normalized not in VALID_QUERY_MODES:
        allowed = ", ".join(sorted(VALID_QUERY_MODES))
        raise HTTPException(status_code=400, detail=f"invalid query mode: {mode}. Allowed: {allowed}")
    return normalized


def _weights_for_mode(mode: str, base_weights: dict[str, float]) -> tuple[dict[str, float], str]:
    w = {
        "w_year": float(base_weights.get("w_year", 0.34)),
        "w_doc_type": float(base_weights.get("w_doc_type", 0.33)),
        "w_authority": float(base_weights.get("w_authority", 0.33)),
    }

    if mode == "year_only":
        return {"w_year": 1.0, "w_doc_type": 0.0, "w_authority": 0.0}, "mode_override_year_only"
    if mode == "doc_type_only":
        return {"w_year": 0.0, "w_doc_type": 1.0, "w_authority": 0.0}, "mode_override_doc_type_only"
    if mode == "no_authority":
        y = max(0.0, w["w_year"])
        t = max(0.0, w["w_doc_type"])
        base = y + t
        if base <= 1e-9:
            return {"w_year": 0.5, "w_doc_type": 0.5, "w_authority": 0.0}, "mode_override_no_authority"
        return {
            "w_year": round(y / base, 6),
            "w_doc_type": round(t / base, 6),
            "w_authority": 0.0,
        }, "mode_override_no_authority"
    return {
        "w_year": round(w["w_year"], 6),
        "w_doc_type": round(w["w_doc_type"], 6),
        "w_authority": round(w["w_authority"], 6),
    }, "runtime_settings"


def _resolver_health_snapshot() -> dict[str, Any]:
    snap = resolver_settings.snapshot()
    return {
        "weights_source": snap["weights_source"],
        "weights": snap["weights"],
        "delta": snap["delta"],
        "weights_version": snap["weights_version"],
        "updated_at": snap["updated_at"],
        "last_tune_at": snap["last_tune_at"],
        "last_error": snap["last_error"] or resolver_tune_last_error,
    }


async def _parse_tune_request_payload(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON payload must be an object")
        payload = ResolverTuneJsonRequest(**body).model_dump()
        payload["dataset"] = normalize_tuning_dataset(payload["dataset"])
        return payload

    form = await request.form()
    dataset: list[dict[str, Any]] | None = None
    if "dataset_file" in form:
        uploaded = form.get("dataset_file")
        if uploaded is not None and hasattr(uploaded, "read"):
            raw = await uploaded.read()
            try:
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"dataset_file parse failed: {exc}") from exc
            dataset = normalize_tuning_dataset(parsed)
    elif "dataset_json" in form:
        raw = str(form.get("dataset_json") or "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"dataset_json parse failed: {exc}") from exc
            dataset = normalize_tuning_dataset(parsed)

    if dataset is None:
        raise HTTPException(status_code=400, detail="dataset missing (use JSON `dataset` or multipart dataset_file)")

    def _form_int(name: str, default: int) -> int:
        try:
            return int(str(form.get(name, default)))
        except (TypeError, ValueError):
            return default

    def _form_float(name: str, default: float) -> float:
        try:
            return float(str(form.get(name, default)))
        except (TypeError, ValueError):
            return default

    return {
        "dataset": dataset,
        "seed": _form_int("seed", 42),
        "dev_ratio": _form_float("dev_ratio", 0.3),
        "step": _form_float("step", 0.05),
        "delta_min": _form_float("delta_min", 0.0),
        "delta_max": _form_float("delta_max", 0.3),
        "delta_step": _form_float("delta_step", 0.05),
    }


@app.on_event("startup")
def startup_bootstrap_demo() -> None:
    global demo_bootstrap_report
    if not settings.demo_bootstrap_enabled:
        demo_bootstrap_report = {
            "status": "disabled",
            "manifest_path": settings.demo_bootstrap_manifest,
            "indexed_docs_before": store.count(),
            "indexed_docs_after": store.count(),
            "documents_total": 0,
            "documents_loaded": 0,
            "chunks_loaded": 0,
            "loaded_sources": [],
            "errors": [],
            "skipped": True,
            "skip_reason": "demo_bootstrap_disabled",
        }
        return

    demo_bootstrap_report = bootstrap_demo_dataset(
        store=store,
        manifest_path=settings.demo_bootstrap_manifest,
        on_empty_only=settings.demo_bootstrap_on_empty_only,
    )


@app.get("/health")
def health() -> dict:
    resolver_snap = _resolver_health_snapshot()
    indexed_docs = store.count()
    vector = store.health_snapshot()
    vector_ok = bool(vector["ok"])
    vector_last_error = vector["last_error"]
    vector_reason = vector["reason"]

    claims_ok = bool(claim_extractor.llm_enabled) and not bool(claim_extractor.last_error)
    nli_ok = bool(contradiction_detector.llm_enabled) and not bool(contradiction_detector.last_error)
    answer_ok = bool(answer_generator.llm_enabled) and not bool(answer_generator.last_error)

    degradations: list[dict] = []
    if not vector_ok:
        degradations.append(
            {
                "component": "vector_store",
                "ok": False,
                "backend": store.backend,
                "reason": vector_reason or "vector_store_degraded",
                "last_error": vector_last_error,
            }
        )

    if not claims_ok:
        degradations.append(
            {
                "component": "llm_claim_extractor",
                "ok": False,
                "provider": claim_extractor.llm.provider,
                "reason": "llm_unavailable" if not claim_extractor.llm_enabled else "llm_runtime_error",
                "last_error": claim_extractor.last_error,
            }
        )

    if not nli_ok:
        degradations.append(
            {
                "component": "llm_nli_detector",
                "ok": False,
                "provider": contradiction_detector.llm.provider,
                "reason": "llm_unavailable"
                if not contradiction_detector.llm_enabled
                else "llm_runtime_error",
                "last_error": contradiction_detector.last_error,
            }
        )

    if not answer_ok:
        degradations.append(
            {
                "component": "llm_answer_generator",
                "ok": False,
                "provider": answer_generator.llm.provider,
                "reason": "llm_unavailable" if not answer_generator.llm_enabled else "llm_runtime_error",
                "last_error": answer_generator.last_error,
            }
        )

    if resolver_snap["last_error"]:
        degradations.append(
            {
                "component": "resolver_scoring",
                "ok": False,
                "backend": "weighted_heuristic",
                "reason": "resolver_settings_error",
                "last_error": resolver_snap["last_error"],
            }
        )

    status = "ok" if not degradations else "degraded"

    return {
        "status": status,
        "vector_backend": store.backend,
        "vector_ok": vector_ok,
        "vector_last_error": vector_last_error,
        "vector_reason": vector_reason,
        "indexed_docs": indexed_docs,
        "degradations": degradations,
        "llm": {
            "claims_enabled": claim_extractor.llm_enabled,
            "claims_ok": claims_ok,
            "claims_provider": claim_extractor.llm.provider,
            "claims_last_error": claim_extractor.last_error,
            "nli_enabled": contradiction_detector.llm_enabled,
            "nli_ok": nli_ok,
            "nli_provider": contradiction_detector.llm.provider,
            "nli_last_error": contradiction_detector.last_error,
            "answer_enabled": answer_generator.llm_enabled,
            "answer_ok": answer_ok,
            "answer_provider": answer_generator.llm.provider,
            "answer_last_error": answer_generator.last_error,
        },
        "resolver": resolver_snap,
        "demo_bootstrap": demo_bootstrap_report,
    }


@app.get("/resolver/settings")
def get_resolver_settings() -> dict:
    return {
        "status": "ok",
        **resolver_settings.snapshot(),
    }


@app.post("/resolver/settings")
def set_resolver_settings(req: ResolverSettingsUpdateRequest) -> dict:
    weights = {
        "w_year": req.w_year,
        "w_doc_type": req.w_doc_type,
        "w_authority": req.w_authority,
    }
    valid, reason = validate_weights(weights)
    if not valid:
        raise HTTPException(status_code=400, detail=reason)

    try:
        snapshot = resolver_settings.set_manual(weights=weights, delta=req.delta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "ok",
        **snapshot,
    }


@app.post("/resolver/tune")
async def tune_resolver_settings(request: Request) -> dict:
    global resolver_tune_last_error
    resolver_tune_last_error = ""
    payload = await _parse_tune_request_payload(request)

    dataset = payload["dataset"]
    seed = int(payload["seed"])
    dev_ratio = float(payload["dev_ratio"])
    step = float(payload["step"])
    delta_min = float(payload["delta_min"])
    delta_max = float(payload["delta_max"])
    delta_step = float(payload["delta_step"])
    if delta_min > delta_max:
        raise HTTPException(status_code=400, detail="delta_min must be <= delta_max")
    if step <= 0 or delta_step <= 0:
        raise HTTPException(status_code=400, detail="step and delta_step must be > 0")

    try:
        result = tune_weights_grid_search(
            dataset=dataset,
            seed=seed,
            dev_ratio=dev_ratio,
            step=step,
            delta_min=delta_min,
            delta_max=delta_max,
            delta_step=delta_step,
            year_half_life=settings.resolver_year_half_life,
        )
    except Exception as exc:
        resolver_tune_last_error = f"resolver_tune_failed: {exc}"
        resolver_settings.set_error(resolver_tune_last_error)
        raise HTTPException(status_code=400, detail=resolver_tune_last_error) from exc

    tuned_at = _utc_now_iso()
    best = result["best_params"]
    snapshot = resolver_settings.apply_tuned(
        weights=best["weights"],
        delta=best["delta"],
        tuned_at=tuned_at,
    )

    report_payload = {
        **result,
        "updated_at": tuned_at,
        "applied_settings": snapshot,
    }
    report_path = Path(settings.resolver_tuning_report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "status": "ok",
        "best_params": result["best_params"],
        "dev_metrics": result["dev_metrics"],
        "test_metrics": result["test_metrics"],
        "split": result["split"],
        "search_space": result["search_space"],
        "top_candidates": result["top_candidates"][:10],
        "saved": {
            "weights_file": str(Path(settings.resolver_weights_file).resolve()),
            "report_file": str(report_path.resolve()),
        },
        "applied_settings": snapshot,
    }


@app.post("/demo/reload")
def demo_reload(force: bool = False) -> dict:
    global demo_bootstrap_report
    demo_bootstrap_report = bootstrap_demo_dataset(
        store=store,
        manifest_path=settings.demo_bootstrap_manifest,
        on_empty_only=not force,
        force=force,
    )
    return demo_bootstrap_report


@app.get("/sources")
def list_sources() -> dict:
    sources = store.list_sources()
    return {
        "status": "ok",
        "vector_backend": store.backend,
        "indexed_docs_total": store.count(),
        "total_sources": len(sources),
        "sources": sources,
    }


@app.delete("/sources/{source_id}")
def delete_source(source_id: str) -> dict:
    report = store.delete_source(source_id)
    return {
        "status": "deleted" if report.get("deleted_chunks", 0) > 0 else "not_found",
        "source_id": report.get("source_id", source_id),
        "deleted_chunks": int(report.get("deleted_chunks", 0)),
        "indexed_docs_total": store.count(),
        "vector_backend": store.backend,
    }


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    source_id: str = Form(...),
    source_title: str = Form(...),
    source_url: str = Form(default=""),
    source_author: str = Form(default=""),
    source_date: str = Form(default=""),
    source_doc_type: str = Form(default=""),
    source_authority: str = Form(default=""),
    authority_method: str = Form(default=""),
    mode: str = Form(default="dedup"),
) -> dict:
    ingest_mode = _normalize_ingest_mode(mode)
    text = await extract_text_from_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty or unsupported file")

    chunks = chunk_text(text, chunk_size=700, overlap=100)
    metadata = {
        "source_id": source_id,
        "source_title": source_title,
        "source_url": source_url,
        "source_author": source_author,
        "source_date": source_date,
        "doc_type": source_doc_type,
        "authority": source_authority,
        "authority_method": authority_method,
    }
    write_report = store.add_documents(chunks, metadata=metadata, mode=ingest_mode)

    return {
        "status": "indexed",
        "source_id": write_report["source_id"],
        "mode": ingest_mode,
        "chunks": write_report["added_chunks"],
        "chunks_received": write_report["received_chunks"],
        "chunks_added": write_report["added_chunks"],
        "chunks_skipped_duplicates": write_report["skipped_duplicates"],
        "chunks_skipped_empty": write_report["skipped_empty"],
        "deleted_before_add": write_report["deleted_before_add"],
        "indexed_docs_total": store.count(),
        "vector_backend": store.backend,
    }


@app.post("/sources/reindex")
async def reindex_source(
    file: UploadFile = File(...),
    source_id: str = Form(...),
    source_title: str = Form(...),
    source_url: str = Form(default=""),
    source_author: str = Form(default=""),
    source_date: str = Form(default=""),
    source_doc_type: str = Form(default=""),
    source_authority: str = Form(default=""),
    authority_method: str = Form(default=""),
) -> dict:
    text = await extract_text_from_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty or unsupported file")

    chunks = chunk_text(text, chunk_size=700, overlap=100)
    metadata = {
        "source_id": source_id,
        "source_title": source_title,
        "source_url": source_url,
        "source_author": source_author,
        "source_date": source_date,
        "doc_type": source_doc_type,
        "authority": source_authority,
        "authority_method": authority_method,
    }
    write_report = store.add_documents(chunks, metadata=metadata, mode="replace")

    return {
        "status": "reindexed",
        "source_id": write_report["source_id"],
        "chunks_received": write_report["received_chunks"],
        "chunks_added": write_report["added_chunks"],
        "chunks_skipped_duplicates": write_report["skipped_duplicates"],
        "chunks_skipped_empty": write_report["skipped_empty"],
        "deleted_before_add": write_report["deleted_before_add"],
        "indexed_docs_total": store.count(),
        "vector_backend": store.backend,
    }


@app.post("/query")
def query(req: QueryRequest, x_run_mode: str | None = Header(default=None, alias="X-Run-Mode")) -> dict:
    output_language = resolve_output_language(req.language, req.question)
    run_mode = _normalize_query_mode(x_run_mode or req.mode)

    components_enabled = {
        "claims": run_mode != "rag_baseline",
        "nli": run_mode != "rag_baseline",
        "resolver": run_mode != "rag_baseline",
        "answer": True,
    }

    resolver_snap = resolver_settings.snapshot()
    effective_weights, effective_source = _weights_for_mode(run_mode, resolver_snap["weights"])
    resolver_settings_effective = {
        "weights": effective_weights,
        "delta": resolver_snap["delta"],
        "weights_source": resolver_snap["weights_source"] if run_mode == "full" else effective_source,
        "weights_version": resolver_snap["weights_version"]
        if run_mode == "full"
        else f"{run_mode}:{resolver_snap['weights_version']}",
        "applied_by_mode": run_mode,
    }

    retrieved = store.search(req.question, k=req.top_k)
    if not retrieved:
        resolver_is_disabled = not components_enabled["resolver"]
        empty_conflict_resolution = {
            "decision": "disabled" if resolver_is_disabled else "both",
            "delta": None if resolver_is_disabled else resolver_settings_effective["delta"],
            "weights": {} if resolver_is_disabled else resolver_settings_effective["weights"],
            "weights_source": "disabled_for_rag_baseline"
            if resolver_is_disabled
            else resolver_settings_effective["weights_source"],
            "weights_version": resolver_settings_effective["weights_version"],
            "pair": {"source_a": None, "source_b": None},
            "scores_by_source": [],
            "reasons": ["resolver_disabled_in_rag_baseline"] if resolver_is_disabled else ["no_retrieved_docs"],
            "uncertainties": ["resolver_disabled"] if resolver_is_disabled else ["no_retrieved_docs"],
            "enabled": not resolver_is_disabled,
        }
        no_data_answer = (
            "Релевантные источники не найдены."
            if output_language == "ru"
            else "No relevant sources were found."
        )
        no_evidence_summary = (
            "Релевантные данные не были найдены."
            if output_language == "ru"
            else "No evidence retrieved"
        )
        empty_claims_stats = {
            "method": "disabled" if not components_enabled["claims"] else "none",
            "provider": claim_extractor.llm.provider,
            "model": claim_extractor.model,
            "llm_enabled": claim_extractor.llm_enabled,
            "docs_total": 0,
            "docs_llm": 0,
            "docs_heuristic": 0,
            "claims_total": 0,
            "last_error": claim_extractor.last_error or "",
        }
        empty_nli_stats = {
            "pairs_total": 0,
            "pairs_compared": 0,
            "pairs_skipped_prefilter": 0,
            "method": "disabled" if not components_enabled["nli"] else "none",
            "provider": contradiction_detector.llm.provider,
            "model": contradiction_detector.model,
            "llm_enabled": contradiction_detector.llm_enabled,
            "last_error": contradiction_detector.last_error or "",
        }
        empty_answer_stats = {
            "method": "not_called",
            "provider": answer_generator.llm.provider,
            "model": answer_generator.model,
            "llm_enabled": answer_generator.llm_enabled,
            "fallback_reason": "no_retrieved_docs",
            "output_language": output_language,
        }
        return {
            "answer": no_data_answer,
            "run_mode": run_mode,
            "components_enabled": components_enabled,
            "resolver_settings_effective": resolver_settings_effective,
            "sources": [],
            "claims": [],
            "contradictions": [],
            "resolution": {
                "summary": no_evidence_summary,
                "confidence": 0.0,
                "dominant_source": "unknown",
                "conflict_count": 0,
                "source_stats": {},
                "conflict_resolution": empty_conflict_resolution,
                **empty_nli_stats,
            },
            "conflict_resolution": empty_conflict_resolution,
            "tuning_info": {
                "weights_source": resolver_settings_effective["weights_source"],
                "weights_version": resolver_settings_effective["weights_version"],
            },
            "meta": {
                "vector_backend": store.backend,
                "top_k": req.top_k,
                "run_mode": run_mode,
                "components_enabled": components_enabled,
                "resolver_settings_effective": resolver_settings_effective,
                "claims": empty_claims_stats,
                "nli": empty_nli_stats,
                "answer": empty_answer_stats,
                "resolver": resolver_snap,
                "relevance": {
                    "relevant_source_ids": [],
                    "score_floor": 0.0,
                    "selected_by_score": [],
                    "selected_by_overlap": [],
                    "method": "none",
                    "docs_before": 0,
                    "docs_after": 0,
                    "claims_before": 0,
                    "claims_after": 0,
                    "contradictions_before": 0,
                    "contradictions_after": 0,
                    "score_ratio": settings.relevance_score_ratio,
                    "min_overlap_tokens": settings.relevance_min_overlap_tokens,
                    "output_language": output_language,
                },
            },
        }

    if run_mode == "rag_baseline":
        baseline_summary = (
            "Режим RAG baseline: конфликтный слой отключен."
            if output_language == "ru"
            else "RAG baseline mode: conflict layer disabled."
        )
        baseline_resolution = {
            "summary": baseline_summary,
            "confidence": 0.5,
            "dominant_source": "unknown",
            "conflict_count": 0,
            "source_stats": {},
            "pairs_total": 0,
            "pairs_compared": 0,
            "pairs_skipped_prefilter": 0,
            "method": "disabled",
            "conflict_resolution": {
                "decision": "disabled",
                "delta": None,
                "weights": {},
                "weights_source": "disabled_for_rag_baseline",
                "weights_version": resolver_settings_effective["weights_version"],
                "pair": {"source_a": None, "source_b": None},
                "scores_by_source": [],
                "reasons": ["resolver_disabled_in_rag_baseline"],
                "uncertainties": ["resolver_disabled"],
                "enabled": False,
            },
        }
        final_answer = answer_generator.generate(
            question=req.question,
            retrieved_docs=retrieved,
            resolution=baseline_resolution,
            claims=[],
            contradictions=[],
            output_language=output_language,
        )
        answer_stats = answer_generator.last_meta
        empty_claims_stats = {
            "method": "disabled",
            "provider": claim_extractor.llm.provider,
            "model": claim_extractor.model,
            "llm_enabled": claim_extractor.llm_enabled,
            "docs_total": 0,
            "docs_llm": 0,
            "docs_heuristic": 0,
            "claims_total": 0,
            "last_error": "",
        }
        empty_nli_stats = {
            "pairs_total": 0,
            "pairs_compared": 0,
            "pairs_skipped_prefilter": 0,
            "method": "disabled",
            "provider": contradiction_detector.llm.provider,
            "model": contradiction_detector.model,
            "llm_enabled": contradiction_detector.llm_enabled,
            "last_error": "",
        }
        return {
            "answer": final_answer,
            "run_mode": run_mode,
            "components_enabled": components_enabled,
            "resolver_settings_effective": resolver_settings_effective,
            "sources": [d["metadata"] for d in retrieved],
            "claims": [],
            "contradictions": [],
            "resolution": baseline_resolution,
            "conflict_resolution": baseline_resolution["conflict_resolution"],
            "tuning_info": {
                "weights_source": "disabled_for_rag_baseline",
                "weights_version": resolver_settings_effective["weights_version"],
            },
            "meta": {
                "vector_backend": store.backend,
                "retrieved": len(retrieved),
                "top_k": req.top_k,
                "run_mode": run_mode,
                "components_enabled": components_enabled,
                "resolver_settings_effective": resolver_settings_effective,
                "claims": empty_claims_stats,
                "nli": empty_nli_stats,
                "answer": answer_stats,
                "resolver": resolver_snap,
                "relevance": {
                    "relevant_source_ids": sorted(
                        {
                            str((d.get("metadata") or {}).get("source_id", "")).strip()
                            for d in retrieved
                            if str((d.get("metadata") or {}).get("source_id", "")).strip()
                        }
                    ),
                    "score_floor": 0.0,
                    "selected_by_score": [],
                    "selected_by_overlap": [],
                    "method": "disabled",
                    "docs_before": len(retrieved),
                    "docs_after": len(retrieved),
                    "claims_before": 0,
                    "claims_after": 0,
                    "contradictions_before": 0,
                    "contradictions_after": 0,
                    "score_ratio": settings.relevance_score_ratio,
                    "min_overlap_tokens": settings.relevance_min_overlap_tokens,
                    "output_language": output_language,
                },
                "llm": {
                    "claims_enabled": claim_extractor.llm_enabled,
                    "nli_enabled": contradiction_detector.llm_enabled,
                    "answer_enabled": answer_generator.llm_enabled,
                },
            },
        }

    claims = claim_extractor.extract_from_documents(retrieved)
    claims_stats = claim_extractor.last_stats
    contradictions = contradiction_detector.detect(claims)
    nli_stats = contradiction_detector.last_stats
    relevance = select_relevant_source_ids(
        question=req.question,
        retrieved_docs=retrieved,
        claims=claims,
        score_ratio=settings.relevance_score_ratio,
        min_overlap_tokens=settings.relevance_min_overlap_tokens,
    )
    relevant_ids = set(relevance["relevant_source_ids"])

    filtered_retrieved = [
        doc for doc in retrieved if str(doc.get("metadata", {}).get("source_id", "")).strip() in relevant_ids
    ]
    filtered_claims = [
        claim for claim in claims if str(claim.get("source_id", "")).strip() in relevant_ids
    ]
    filtered_contradictions = [
        conflict
        for conflict in contradictions
        if str(conflict.get("claim_a", {}).get("source_id", "")).strip() in relevant_ids
        and str(conflict.get("claim_b", {}).get("source_id", "")).strip() in relevant_ids
    ]

    if not filtered_retrieved:
        filtered_retrieved = retrieved
        filtered_claims = claims
        filtered_contradictions = contradictions

    use_override = run_mode in {"year_only", "doc_type_only", "no_authority"}
    resolution = resolver.resolve(
        filtered_claims,
        filtered_contradictions,
        nli_stats=nli_stats,
        output_language=output_language,
        source_metadatas=[d.get("metadata", {}) for d in filtered_retrieved],
        override_weights=effective_weights if use_override else None,
        override_delta=resolver_settings_effective["delta"] if use_override else None,
        override_weights_source=resolver_settings_effective["weights_source"] if use_override else None,
    )
    conflict_resolution = dict(resolution.get("conflict_resolution", {}))
    if conflict_resolution:
        resolver_settings_effective = {
            "weights": dict(conflict_resolution.get("weights", resolver_settings_effective["weights"])),
            "delta": float(conflict_resolution.get("delta", resolver_settings_effective["delta"])),
            "weights_source": str(
                conflict_resolution.get("weights_source", resolver_settings_effective["weights_source"])
            ),
            "weights_version": str(
                conflict_resolution.get("weights_version", resolver_settings_effective["weights_version"])
            ),
            "applied_by_mode": run_mode,
        }

    final_answer = answer_generator.generate(
        question=req.question,
        retrieved_docs=filtered_retrieved,
        resolution=resolution,
        claims=filtered_claims,
        contradictions=filtered_contradictions,
        output_language=output_language,
    )
    answer_stats = answer_generator.last_meta

    return {
        "answer": final_answer,
        "run_mode": run_mode,
        "components_enabled": components_enabled,
        "resolver_settings_effective": resolver_settings_effective,
        "sources": [d["metadata"] for d in filtered_retrieved],
        "claims": filtered_claims,
        "contradictions": filtered_contradictions,
        "resolution": resolution,
        "conflict_resolution": conflict_resolution,
        "tuning_info": {
            "weights_source": resolver_settings_effective["weights_source"],
            "weights_version": resolver_settings_effective["weights_version"],
        },
        "meta": {
            "vector_backend": store.backend,
            "retrieved": len(filtered_retrieved),
            "top_k": req.top_k,
            "run_mode": run_mode,
            "components_enabled": components_enabled,
            "resolver_settings_effective": resolver_settings_effective,
            "claims": claims_stats,
            "nli": nli_stats,
            "answer": answer_stats,
            "resolver": resolver_snap,
            "relevance": {
                **relevance,
                "docs_before": len(retrieved),
                "docs_after": len(filtered_retrieved),
                "claims_before": len(claims),
                "claims_after": len(filtered_claims),
                "contradictions_before": len(contradictions),
                "contradictions_after": len(filtered_contradictions),
                "score_ratio": settings.relevance_score_ratio,
                "min_overlap_tokens": settings.relevance_min_overlap_tokens,
                "output_language": output_language,
            },
            "llm": {
                "claims_enabled": claim_extractor.llm_enabled,
                "nli_enabled": contradiction_detector.llm_enabled,
                "answer_enabled": answer_generator.llm_enabled,
            },
        },
    }
