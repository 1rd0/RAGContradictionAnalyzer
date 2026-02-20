from __future__ import annotations

import json
import re
from typing import Any


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    prepared = normalize_whitespace(text)
    if not prepared:
        return []

    # Basic multilingual sentence split; good enough as fallback.
    parts = re.split(r"(?<=[.!?])\s+", prepared)
    return [p.strip() for p in parts if p.strip()]


def parse_json_payload(raw: str) -> Any | None:
    candidate = raw.strip()

    block_match = re.search(r"```json\s*(.*?)\s*```", candidate, flags=re.DOTALL | re.IGNORECASE)
    if block_match:
        candidate = block_match.group(1).strip()

    for opener, closer in (("[", "]"), ("{", "}")):
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end != -1 and end > start:
            snippet = candidate[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                continue

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None
