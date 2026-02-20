from __future__ import annotations

import re
from typing import Any

_STOP_RU = {"и", "в", "во", "на", "а", "но", "что", "это", "как", "к", "ко", "по", "из", "за", "для", "при", "не", "нет"}
_STOP_EN = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "with", "as", "is", "are", "was", "were", "be", "not", "no"}


def _norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _tokens(s: str) -> set[str]:
    s = _norm_text(s)
    s = re.sub(r"[^0-9a-zа-яё\s\-]", " ", s, flags=re.IGNORECASE)
    toks = [t for t in s.split() if len(t) >= 3]
    return {t for t in toks if t not in _STOP_RU and t not in _STOP_EN}


def _source_id_from_doc(doc: dict[str, Any]) -> str:
    return str(doc.get("metadata", {}).get("source_id", "")).strip()


def select_relevant_source_ids(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    score_ratio: float = 0.98,
    min_overlap_tokens: int = 2,
) -> dict[str, Any]:
    if not retrieved_docs:
        return {
            "relevant_source_ids": [],
            "score_floor": 0.0,
            "selected_by_score": [],
            "selected_by_overlap": [],
            "method": "none",
        }

    # Clamp unsafe values to keep behavior deterministic.
    score_ratio = max(0.0, min(score_ratio, 1.0))
    min_overlap_tokens = max(1, int(min_overlap_tokens))

    sorted_docs = sorted(retrieved_docs, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    best_score = float(sorted_docs[0].get("score", 0.0))
    score_floor = best_score * score_ratio if best_score > 0 else 0.0

    selected_by_score: set[str] = set()
    for idx, doc in enumerate(sorted_docs):
        source_id = _source_id_from_doc(doc)
        if not source_id:
            continue
        score = float(doc.get("score", 0.0))
        if idx == 0 or score >= score_floor:
            selected_by_score.add(source_id)

    q_tokens = _tokens(question)
    selected_by_overlap: set[str] = set()
    if q_tokens:
        for claim in claims:
            source_id = str(claim.get("source_id", "")).strip()
            if not source_id:
                continue
            overlap = len(_tokens(str(claim.get("claim", ""))) & q_tokens)
            if overlap >= min_overlap_tokens:
                selected_by_overlap.add(source_id)

    # Precision-first: if intersection exists, keep only mutually selected sources.
    relevant_ids = selected_by_score.copy()
    method = "score_only"
    if selected_by_overlap:
        intersected = selected_by_score & selected_by_overlap
        if intersected:
            relevant_ids = intersected
            method = "score_and_overlap"
        else:
            relevant_ids = selected_by_overlap
            method = "overlap_only"

    if not relevant_ids and selected_by_score:
        relevant_ids = selected_by_score
        method = "score_fallback"

    return {
        "relevant_source_ids": sorted(relevant_ids),
        "score_floor": round(score_floor, 4),
        "selected_by_score": sorted(selected_by_score),
        "selected_by_overlap": sorted(selected_by_overlap),
        "method": method,
    }
