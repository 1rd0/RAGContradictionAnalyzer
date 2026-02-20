from __future__ import annotations

import re
from datetime import datetime
from typing import Any


DEFAULT_DOC_TYPE_SCORES = {
    "guideline": 0.95,
    "standard": 0.9,
    "review": 0.78,
    "study": 0.7,
    "protocol": 0.72,
    "web": 0.45,
    "unknown": 0.55,
}

DOC_TYPE_ALIASES = {
    "guide": "guideline",
    "guidelines": "guideline",
    "recommendation": "guideline",
    "recommendations": "guideline",
    "standard": "standard",
    "norm": "standard",
    "review": "review",
    "обзор": "review",
    "study": "study",
    "research": "study",
    "trial": "study",
    "protocol": "protocol",
    "протокол": "protocol",
    "web": "web",
    "blog": "web",
    "news": "web",
}


def clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_year(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    if re.fullmatch(r"\d{4}", text):
        year = int(text)
        return year if 1900 <= year <= 2100 else None

    match = re.search(r"(19\d{2}|20\d{2}|2100)", text)
    if match:
        return int(match.group(1))
    return None


def year_score(year: int | None, now_year: int | None = None, half_life: float = 6.0) -> float:
    if now_year is None:
        now_year = datetime.utcnow().year
    if year is None:
        return 0.5
    if half_life <= 0:
        half_life = 6.0

    age = max(0, int(now_year) - int(year))
    # Exponential decay: score halves every `half_life` years.
    score = 0.5 ** (age / float(half_life))
    return round(clamp_01(score), 4)


def normalize_doc_type(raw_doc_type: str | None) -> str:
    if not raw_doc_type:
        return "unknown"
    token = str(raw_doc_type).strip().lower()
    token = token.replace("-", "_")
    if token in DEFAULT_DOC_TYPE_SCORES:
        return token
    return DOC_TYPE_ALIASES.get(token, token if token in DEFAULT_DOC_TYPE_SCORES else "unknown")


def infer_doc_type(meta: dict[str, Any]) -> tuple[str, str]:
    explicit = str(meta.get("doc_type") or meta.get("source_doc_type") or "").strip()
    if explicit:
        return normalize_doc_type(explicit), "manual"

    joined = " ".join(
        [
            str(meta.get("source_title", "")),
            str(meta.get("source_url", "")),
            str(meta.get("file_path", "")),
        ]
    ).lower()
    if not joined.strip():
        return "unknown", "unknown"

    if any(token in joined for token in ["guideline", "recommend", "рекомендац", "гайд"]):
        return "guideline", "heuristic"
    if any(token in joined for token in ["standard", "стандарт", "norm"]):
        return "standard", "heuristic"
    if any(token in joined for token in ["review", "обзор"]):
        return "review", "heuristic"
    if any(token in joined for token in ["study", "исслед", "trial"]):
        return "study", "heuristic"
    if any(token in joined for token in ["protocol", "протокол"]):
        return "protocol", "heuristic"
    if any(token in joined for token in ["http", "www", "blog", "news"]):
        return "web", "heuristic"
    return "unknown", "unknown"


def doc_type_score(doc_type: str | None, table: dict[str, float] | None = None) -> float:
    table = table or DEFAULT_DOC_TYPE_SCORES
    normalized = normalize_doc_type(doc_type)
    score = table.get(normalized, table.get("unknown", 0.55))
    return round(clamp_01(score), 4)


def authority_score(meta: dict[str, Any]) -> tuple[float, str, str]:
    raw = meta.get("authority")
    method = str(meta.get("authority_method", "")).strip().lower()
    if raw is not None and str(raw).strip() != "":
        try:
            score = clamp_01(float(raw))
            out_method = method if method in {"manual", "heuristic", "unknown"} else "manual"
            return round(score, 4), out_method, "authority_from_metadata"
        except (TypeError, ValueError):
            pass

    doc_type, doc_type_method = infer_doc_type(meta)
    base = {
        "guideline": 0.9,
        "standard": 0.86,
        "review": 0.72,
        "study": 0.67,
        "protocol": 0.69,
        "web": 0.45,
        "unknown": 0.5,
    }.get(doc_type, 0.5)

    author = str(meta.get("source_author", "")).lower()
    title = str(meta.get("source_title", "")).lower()
    joined = f"{author} {title}"
    if any(token in joined for token in ["who", "cdc", "минздрав", "nih", "ema"]):
        base = min(1.0, base + 0.08)

    if doc_type_method == "unknown":
        return round(base, 4), "unknown", "authority_unknown_proxy"
    return round(base, 4), "heuristic", "authority_inferred_from_doc_type_author"


def extract_source_year(meta: dict[str, Any]) -> tuple[int | None, str]:
    explicit_year = parse_year(meta.get("source_year"))
    if explicit_year is not None:
        return explicit_year, "manual"
    year = parse_year(meta.get("source_date"))
    if year is not None:
        return year, "heuristic"
    return None, "unknown"


def validate_weights(weights: dict[str, float]) -> tuple[bool, str]:
    required = {"w_year", "w_doc_type", "w_authority"}
    if set(weights.keys()) != required:
        return False, "weights must contain exactly w_year,w_doc_type,w_authority"

    try:
        numeric = {k: float(v) for k, v in weights.items()}
    except (TypeError, ValueError):
        return False, "weights must be numeric"

    if any(v < 0 for v in numeric.values()):
        return False, "weights must be >= 0"

    total = sum(numeric.values())
    if abs(total - 1.0) > 1e-6:
        return False, f"weights must sum to 1.0 (got {total:.6f})"
    return True, ""


def compute_score(
    meta: dict[str, Any],
    weights: dict[str, float],
    now_year: int | None = None,
    year_half_life: float = 6.0,
    doc_type_table: dict[str, float] | None = None,
) -> dict[str, Any]:
    if now_year is None:
        now_year = datetime.utcnow().year

    valid, reason = validate_weights(weights)
    if not valid:
        raise ValueError(reason)

    year, year_method = extract_source_year(meta)
    y = year_score(year=year, now_year=now_year, half_life=year_half_life)

    doc_type, doc_type_method = infer_doc_type(meta)
    t = doc_type_score(doc_type=doc_type, table=doc_type_table)

    a, authority_method, authority_reason = authority_score(meta)

    weighted = (
        float(weights["w_year"]) * y
        + float(weights["w_doc_type"]) * t
        + float(weights["w_authority"]) * a
    )
    total = round(clamp_01(weighted), 6)
    return {
        "score": total,
        "factors": {
            "year": y,
            "doc_type": t,
            "authority": a,
        },
        "contributions": {
            "year": round(float(weights["w_year"]) * y, 6),
            "doc_type": round(float(weights["w_doc_type"]) * t, 6),
            "authority": round(float(weights["w_authority"]) * a, 6),
        },
        "source_year": year,
        "source_year_method": year_method,
        "doc_type": doc_type,
        "doc_type_method": doc_type_method,
        "authority": a,
        "authority_method": authority_method,
        "authority_reason": authority_reason,
    }


def choose_by_delta(score_a: float, score_b: float, delta: float) -> tuple[str, float]:
    diff = float(score_a) - float(score_b)
    if diff > float(delta):
        return "A", diff
    if -diff > float(delta):
        return "B", diff
    return "both", diff
