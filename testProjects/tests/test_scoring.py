from app.nlp.scoring import compute_score, doc_type_score, year_score


def test_year_score_decay() -> None:
    recent = year_score(2025, now_year=2026, half_life=6.0)
    old = year_score(2010, now_year=2026, half_life=6.0)
    missing = year_score(None, now_year=2026, half_life=6.0)

    assert recent > old
    assert 0 <= old <= 1
    assert missing == 0.5


def test_doc_type_score_defaults() -> None:
    assert doc_type_score("guideline") > doc_type_score("web")
    assert doc_type_score("unknown") == doc_type_score("non_existing_type")


def test_compute_score_has_explainable_fields() -> None:
    meta = {
        "source_id": "s1",
        "source_date": "2025-01-01",
        "doc_type": "review",
        "authority": 0.8,
        "authority_method": "manual",
    }
    weights = {"w_year": 0.3, "w_doc_type": 0.3, "w_authority": 0.4}
    score = compute_score(meta, weights=weights, now_year=2026)

    assert "factors" in score
    assert "contributions" in score
    assert "score" in score
    assert abs(sum(score["contributions"].values()) - score["score"]) < 1e-5
