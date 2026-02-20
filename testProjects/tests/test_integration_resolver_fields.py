from app.main import QueryRequest, health, query


def test_health_contains_resolver_snapshot() -> None:
    resp = health()
    assert "resolver" in resp
    assert "weights" in resp["resolver"]
    assert "delta" in resp["resolver"]
    assert "weights_source" in resp["resolver"]


def test_query_contains_conflict_resolution_fields(monkeypatch) -> None:
    import app.main as main_module

    retrieved = [
        {
            "id": "a-1",
            "text": "A text",
            "metadata": {
                "source_id": "A",
                "source_title": "Source A",
                "source_date": "2025-01-01",
                "doc_type": "review",
                "authority": 0.7,
                "authority_method": "manual",
            },
            "score": 0.9,
        },
        {
            "id": "b-1",
            "text": "B text",
            "metadata": {
                "source_id": "B",
                "source_title": "Source B",
                "source_date": "2024-01-01",
                "doc_type": "review",
                "authority": 0.65,
                "authority_method": "manual",
            },
            "score": 0.88,
        },
    ]
    claims = [
        {
            "claim": "X is true.",
            "source_id": "A",
            "source_title": "Source A",
            "source_url": "",
            "chunk_id": 0,
            "retrieval_score": 0.9,
            "method": "heuristic",
            "provider": "none",
            "model": "",
        },
        {
            "claim": "X is not true.",
            "source_id": "B",
            "source_title": "Source B",
            "source_url": "",
            "chunk_id": 0,
            "retrieval_score": 0.88,
            "method": "heuristic",
            "provider": "none",
            "model": "",
        },
    ]
    contradictions = [
        {
            "claim_a": claims[0],
            "claim_b": claims[1],
            "label": "contradiction",
            "score": 0.8,
            "reason": "test",
            "method": "heuristic",
        }
    ]

    monkeypatch.setattr(main_module.store, "search", lambda *_args, **_kwargs: retrieved)
    monkeypatch.setattr(main_module.claim_extractor, "extract_from_documents", lambda *_args, **_kwargs: claims)
    monkeypatch.setattr(main_module.contradiction_detector, "detect", lambda *_args, **_kwargs: contradictions)
    monkeypatch.setattr(main_module.answer_generator, "generate", lambda **_kwargs: "ok")

    main_module.claim_extractor.last_stats = {
        "method": "heuristic",
        "provider": "none",
        "model": "",
        "llm_enabled": False,
        "docs_total": 2,
        "docs_llm": 0,
        "docs_heuristic": 2,
        "claims_total": 2,
        "last_error": "",
    }
    main_module.contradiction_detector.last_stats = {
        "pairs_total": 1,
        "pairs_compared": 1,
        "pairs_skipped_prefilter": 0,
        "method": "heuristic",
        "provider": "none",
        "model": "",
        "llm_enabled": False,
        "last_error": "",
    }
    main_module.answer_generator.last_meta = {
        "method": "fallback",
        "provider": "none",
        "model": "",
        "llm_enabled": False,
        "fallback_reason": "",
    }

    response = query(QueryRequest(question="Is X true?", top_k=5, language="en"))
    assert "conflict_resolution" in response
    assert "tuning_info" in response
    assert "weights" in response["conflict_resolution"]
    assert "scores_by_source" in response["conflict_resolution"]
