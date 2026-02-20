from __future__ import annotations

import re


def detect_language_from_text(text: str) -> str:
    """Very lightweight RU/EN detector based on Cyrillic presence."""
    if re.search(r"[а-яёА-ЯЁ]", text or ""):
        return "ru"
    return "en"


def resolve_output_language(requested: str | None, text_hint: str = "") -> str:
    value = str(requested or "").strip().lower()
    if value in {"ru", "en"}:
        return value
    return detect_language_from_text(text_hint)
