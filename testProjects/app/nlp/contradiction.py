from __future__ import annotations

import re
from typing import Any

from app.utils.llm import GroqChatClient
from app.utils.text import parse_json_payload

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


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def should_compare(claim_a: str, claim_b: str, min_jaccard: float = 0.10) -> bool:
    na = _norm_text(claim_a)
    nb = _norm_text(claim_b)
    if na == nb:
        return False

    ta = _tokens(na)
    tb = _tokens(nb)
    if not ta or not tb:
        return False

    if len(ta & tb) == 0:
        return False

    if _jaccard(ta, tb) < min_jaccard:
        return False

    return True


class ContradictionDetector:
    """NLI-style contradiction detector via Groq (with heuristic fallback)."""

    def __init__(
        self,
        groq_api_key: str = "",
        groq_base_url: str = "https://api.groq.com/openai/v1",
        model: str = "llama-3.3-70b-versatile",
        min_confidence: float = 0.55,
        max_pairs: int = 20,
        prefilter_min_jaccard: float = 0.10,
    ) -> None:
        self.model = model
        self.min_confidence = min_confidence
        self.max_pairs = max_pairs
        self.prefilter_min_jaccard = prefilter_min_jaccard
        self.llm = GroqChatClient(
            api_key=groq_api_key,
            base_url=groq_base_url,
            model=model,
        )
        self.last_error = self.llm.last_error
        self.last_stats: dict[str, Any] = {
            "pairs_total": 0,
            "pairs_compared": 0,
            "pairs_skipped_prefilter": 0,
            "method": "none",
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "last_error": self.last_error or "",
        }

    @property
    def llm_enabled(self) -> bool:
        return self.llm.enabled

    def _candidate_pairs(self, claims: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                c1 = claims[i]
                c2 = claims[j]
                # Compare across sources first; conflicts in one source are usually less informative.
                if c1.get("source_id") and c2.get("source_id") and c1.get("source_id") == c2.get("source_id"):
                    continue
                pairs.append((c1, c2))
                if len(pairs) >= self.max_pairs:
                    return pairs
        return pairs

    def _classify_with_llm(self, claim_a: str, claim_b: str) -> dict[str, Any] | None:
        if not self.llm_enabled:
            return None

        prompt = (
            "Classify relation between Claim A and Claim B. Return strict JSON only: "
            '{"label":"contradiction|entailment|neutral","score":0.0,"reason":"short"}.\n\n'
            f"Claim A: {claim_a}\n"
            f"Claim B: {claim_b}"
        )

        system_prompt = "You are an NLI classifier. Output strict JSON only."

        raw, err = self.llm.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=220,
        )
        if err:
            self.last_error = err
            return None

        payload = parse_json_payload(raw)
        if isinstance(payload, dict):
            self.last_error = ""
            label = str(payload.get("label", "neutral")).strip().lower()
            try:
                score = float(payload.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            reason = str(payload.get("reason", "llm_nli")).strip()
            return {
                "label": label,
                "score": max(0.0, min(score, 1.0)),
                "reason": reason,
                "method": "llm_nli",
            }

        self.last_error = "llm_nli_json_parse_failed"
        return None

    def _classify_heuristic(self, claim_a: str, claim_b: str) -> dict[str, Any]:
        c1 = claim_a.lower()
        c2 = claim_b.lower()
        overlap = set(c1.split()).intersection(set(c2.split()))

        neg_tokens = {"not", "no", "never", "none", "нет", "не"}
        neg_a = any(tok in c1.split() for tok in neg_tokens)
        neg_b = any(tok in c2.split() for tok in neg_tokens)

        if neg_a ^ neg_b and len(overlap) >= 2:
            return {
                "label": "contradiction",
                "score": 0.56,
                "reason": "heuristic_negation_overlap",
                "method": "heuristic",
            }
        if len(overlap) >= 4:
            return {
                "label": "entailment",
                "score": 0.51,
                "reason": "heuristic_overlap",
                "method": "heuristic",
            }
        return {"label": "neutral", "score": 0.5, "reason": "heuristic_default", "method": "heuristic"}

    def detect(self, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        contradictions: list[dict[str, Any]] = []
        pairs_total = 0
        pairs_compared = 0
        pairs_skipped_prefilter = 0
        llm_used = 0
        heuristic_used = 0

        for claim_a, claim_b in self._candidate_pairs(claims):
            pairs_total += 1
            if not should_compare(
                claim_a.get("claim", ""),
                claim_b.get("claim", ""),
                min_jaccard=self.prefilter_min_jaccard,
            ):
                pairs_skipped_prefilter += 1
                continue

            pairs_compared += 1
            result = self._classify_with_llm(claim_a["claim"], claim_b["claim"])
            if result is None:
                result = self._classify_heuristic(claim_a["claim"], claim_b["claim"])

            if result.get("method") == "llm_nli":
                llm_used += 1
            else:
                heuristic_used += 1

            if result["label"] == "contradiction" and result["score"] >= self.min_confidence:
                contradictions.append(
                    {
                        "claim_a": claim_a,
                        "claim_b": claim_b,
                        "label": "contradiction",
                        "score": round(float(result["score"]), 4),
                        "reason": result["reason"],
                        "method": result.get("method", "heuristic"),
                    }
                )

        method = "none"
        if llm_used and heuristic_used:
            method = "hybrid"
        elif llm_used:
            method = "llm_nli"
        elif heuristic_used:
            method = "heuristic"

        self.last_stats = {
            "pairs_total": int(pairs_total),
            "pairs_compared": int(pairs_compared),
            "pairs_skipped_prefilter": int(pairs_skipped_prefilter),
            "method": method,
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "last_error": self.last_error or "",
        }

        return contradictions
