from app.nlp.resolver import ConflictResolver
from app.utils.lang import resolve_output_language


def test_resolve_output_language_prefers_requested_language() -> None:
    assert resolve_output_language("ru", "Is this English?") == "ru"
    assert resolve_output_language("en", "Это русский текст") == "en"


def test_resolve_output_language_auto_detects_text() -> None:
    assert resolve_output_language("auto", "Это русский текст") == "ru"
    assert resolve_output_language("", "This is English text") == "en"


def test_conflict_resolver_summary_localized_ru() -> None:
    resolver = ConflictResolver()
    claims = [
        {"source_id": "a", "claim": "A"},
        {"source_id": "b", "claim": "B"},
    ]
    contradictions = [
        {"claim_a": {"source_id": "a"}, "claim_b": {"source_id": "b"}, "label": "contradiction", "score": 1.0}
    ]
    result = resolver.resolve(claims, contradictions, output_language="ru")
    assert "Обнаружены противоречивые утверждения" in result["summary"]


def test_conflict_resolver_summary_localized_en() -> None:
    resolver = ConflictResolver()
    claims = [{"source_id": "a", "claim": "A"}]
    contradictions: list[dict] = []
    result = resolver.resolve(claims, contradictions, output_language="en")
    assert "No direct contradictions were detected" in result["summary"]
