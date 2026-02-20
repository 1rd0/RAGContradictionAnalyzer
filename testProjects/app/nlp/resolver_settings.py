from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.nlp.scoring import validate_weights


ALLOWED_SOURCES = {"default", "file", "manual", "tuned"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ResolverSettingsManager:
    def __init__(
        self,
        weights_file: str,
        default_weights: dict[str, float],
        default_delta: float,
        preferred_source: str = "default",
    ) -> None:
        self.weights_file = Path(weights_file)
        self.default_weights = self._normalize_weights(default_weights)
        self.default_delta = float(default_delta)
        self.preferred_source = (
            preferred_source if preferred_source in ALLOWED_SOURCES else "default"
        )

        self.weights: dict[str, float] = dict(self.default_weights)
        self.delta: float = float(self.default_delta)
        self.weights_source: str = "default"
        self.updated_at: str = _utc_now_iso()
        self.last_tune_at: str | None = None
        self.last_error: str = ""
        valid, reason = validate_weights(self.default_weights)
        if not valid:
            self.default_weights = {
                "w_year": 0.34,
                "w_doc_type": 0.33,
                "w_authority": 0.33,
            }
            self.last_error = f"resolver_default_weights_invalid: {reason}"
        self._load_from_file_if_any()

    @staticmethod
    def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
        return {
            "w_year": round(float(weights.get("w_year", 0.0)), 6),
            "w_doc_type": round(float(weights.get("w_doc_type", 0.0)), 6),
            "w_authority": round(float(weights.get("w_authority", 0.0)), 6),
        }

    @staticmethod
    def _validate_delta(delta: float) -> tuple[bool, str]:
        value = float(delta)
        if value < 0 or value > 1:
            return False, "delta must be in range [0..1]"
        return True, ""

    def _version_hash(self) -> str:
        raw = json.dumps(
            {
                "weights": self.weights,
                "delta": round(self.delta, 6),
            },
            sort_keys=True,
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def _load_from_file_if_any(self) -> None:
        if not self.weights_file.exists():
            self.weights_source = "default" if self.preferred_source == "default" else self.preferred_source
            return

        try:
            payload = json.loads(self.weights_file.read_text(encoding="utf-8"))
            weights = self._normalize_weights(payload.get("weights", {}))
            delta = float(payload.get("delta", self.default_delta))

            ok_weights, reason_weights = validate_weights(weights)
            ok_delta, reason_delta = self._validate_delta(delta)
            if not ok_weights:
                raise ValueError(f"invalid weights in file: {reason_weights}")
            if not ok_delta:
                raise ValueError(f"invalid delta in file: {reason_delta}")

            source = str(payload.get("weights_source", "file")).strip().lower()
            self.weights = weights
            self.delta = delta
            self.weights_source = source if source in ALLOWED_SOURCES else "file"
            self.updated_at = str(payload.get("updated_at") or _utc_now_iso())
            self.last_tune_at = payload.get("last_tune_at")
            self.last_error = ""
        except Exception as exc:
            self.weights = dict(self.default_weights)
            self.delta = float(self.default_delta)
            self.weights_source = "default"
            self.updated_at = _utc_now_iso()
            self.last_error = f"resolver_weights_load_failed: {exc}"

    def _save(self) -> None:
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.weights,
            "delta": round(self.delta, 6),
            "weights_source": self.weights_source,
            "updated_at": self.updated_at,
            "last_tune_at": self.last_tune_at,
        }
        self.weights_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def set_manual(self, weights: dict[str, float], delta: float) -> dict[str, Any]:
        normalized = self._normalize_weights(weights)
        ok_weights, reason_weights = validate_weights(normalized)
        ok_delta, reason_delta = self._validate_delta(float(delta))
        if not ok_weights:
            raise ValueError(reason_weights)
        if not ok_delta:
            raise ValueError(reason_delta)

        self.weights = normalized
        self.delta = float(delta)
        self.weights_source = "manual"
        self.updated_at = _utc_now_iso()
        self.last_error = ""
        self._save()
        return self.snapshot()

    def apply_tuned(
        self,
        weights: dict[str, float],
        delta: float,
        tuned_at: str | None = None,
    ) -> dict[str, Any]:
        normalized = self._normalize_weights(weights)
        ok_weights, reason_weights = validate_weights(normalized)
        ok_delta, reason_delta = self._validate_delta(float(delta))
        if not ok_weights:
            raise ValueError(reason_weights)
        if not ok_delta:
            raise ValueError(reason_delta)

        self.weights = normalized
        self.delta = float(delta)
        self.weights_source = "tuned"
        self.updated_at = _utc_now_iso()
        self.last_tune_at = tuned_at or self.updated_at
        self.last_error = ""
        self._save()
        return self.snapshot()

    def set_error(self, message: str) -> None:
        self.last_error = str(message or "").strip()

    def snapshot(self) -> dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "delta": round(float(self.delta), 6),
            "weights_source": self.weights_source,
            "updated_at": self.updated_at,
            "last_tune_at": self.last_tune_at,
            "last_error": self.last_error,
            "weights_version": self._version_hash(),
        }
