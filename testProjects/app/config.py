from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    _project_root = Path(__file__).resolve().parent.parent
    load_dotenv(_project_root / ".env")
    load_dotenv()
except Exception:
    # Environment can still be provided by container/runtime.
    pass


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    host: str
    port: int

    chroma_persist_dir: str
    chroma_collection: str
    embedding_model: str

    groq_api_key: str
    groq_base_url: str
    groq_claims_model: str
    groq_nli_model: str
    groq_generation_model: str

    max_claims_per_doc: int
    max_nli_pairs: int
    nli_min_confidence: float
    relevance_score_ratio: float
    relevance_min_overlap_tokens: int
    resolver_weights_file: str
    resolver_default_w_year: float
    resolver_default_w_doc_type: float
    resolver_default_w_authority: float
    resolver_default_delta: float
    resolver_weights_source: str
    resolver_year_half_life: float
    resolver_tuning_report_file: str

    demo_bootstrap_enabled: bool
    demo_bootstrap_manifest: str
    demo_bootstrap_on_empty_only: bool


def get_settings() -> Settings:
    return Settings(
        host=os.getenv("HOST", "0.0.0.0"),
        port=_int_env("PORT", 8080),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "storage/chroma"),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "rag_docs"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "default"),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        groq_claims_model=os.getenv("GROQ_CLAIMS_MODEL", "llama-3.3-70b-versatile"),
        groq_nli_model=os.getenv("GROQ_NLI_MODEL", "llama-3.3-70b-versatile"),
        groq_generation_model=os.getenv("GROQ_GENERATION_MODEL", "llama-3.3-70b-versatile"),
        max_claims_per_doc=_int_env("MAX_CLAIMS_PER_DOC", 4),
        max_nli_pairs=_int_env("MAX_NLI_PAIRS", 20),
        nli_min_confidence=_float_env("NLI_MIN_CONFIDENCE", 0.55),
        relevance_score_ratio=_float_env("RELEVANCE_SCORE_RATIO", 0.98),
        relevance_min_overlap_tokens=_int_env("RELEVANCE_MIN_OVERLAP_TOKENS", 2),
        resolver_weights_file=os.getenv("RESOLVER_WEIGHTS_FILE", "storage/resolver_weights.json"),
        resolver_default_w_year=_float_env("RESOLVER_DEFAULT_W_YEAR", 0.34),
        resolver_default_w_doc_type=_float_env("RESOLVER_DEFAULT_W_DOC_TYPE", 0.33),
        resolver_default_w_authority=_float_env("RESOLVER_DEFAULT_W_AUTHORITY", 0.33),
        resolver_default_delta=_float_env("RESOLVER_DEFAULT_DELTA", 0.1),
        resolver_weights_source=os.getenv("RESOLVER_WEIGHTS_SOURCE", "default"),
        resolver_year_half_life=_float_env("RESOLVER_YEAR_HALF_LIFE", 6.0),
        resolver_tuning_report_file=os.getenv(
            "RESOLVER_TUNING_REPORT_FILE",
            "storage/resolver_tuning_report.json",
        ),
        demo_bootstrap_enabled=_bool_env("DEMO_BOOTSTRAP_ENABLED", True),
        demo_bootstrap_manifest=os.getenv("DEMO_BOOTSTRAP_MANIFEST", "data/demo/manifest.json"),
        demo_bootstrap_on_empty_only=_bool_env("DEMO_BOOTSTRAP_ON_EMPTY_ONLY", True),
    )
