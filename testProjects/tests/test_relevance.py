from app.nlp.relevance import select_relevant_source_ids


def test_select_relevant_source_ids_keeps_topic_sources() -> None:
    question = "Безопасна ли вакцина против вируса X для взрослых?"
    retrieved = [
        {"score": 0.72, "metadata": {"source_id": "ru-med-1"}},
        {"score": 0.71, "metadata": {"source_id": "ru-med-2"}},
        {"score": 0.69, "metadata": {"source_id": "ru-sleep-1"}},
    ]
    claims = [
        {"source_id": "ru-med-1", "claim": "Вакцина против вируса X безопасна для взрослых."},
        {"source_id": "ru-med-2", "claim": "Вакцина против вируса X не безопасна для взрослых."},
        {"source_id": "ru-sleep-1", "claim": "Сон менее 6 часов ухудшает концентрацию у взрослых."},
    ]

    info = select_relevant_source_ids(
        question=question,
        retrieved_docs=retrieved,
        claims=claims,
        score_ratio=0.98,
        min_overlap_tokens=2,
    )

    assert set(info["relevant_source_ids"]) == {"ru-med-1", "ru-med-2"}
    assert "ru-sleep-1" not in set(info["relevant_source_ids"])


def test_select_relevant_source_ids_has_fallback_to_score() -> None:
    question = "Неизвестный вопрос без совпадений"
    retrieved = [
        {"score": 0.82, "metadata": {"source_id": "s1"}},
        {"score": 0.81, "metadata": {"source_id": "s2"}},
    ]
    claims = [
        {"source_id": "s1", "claim": "abc def"},
        {"source_id": "s2", "claim": "ghi jkl"},
    ]

    info = select_relevant_source_ids(
        question=question,
        retrieved_docs=retrieved,
        claims=claims,
        score_ratio=0.98,
        min_overlap_tokens=3,
    )

    assert info["relevant_source_ids"]
    assert "s1" in set(info["relevant_source_ids"])
