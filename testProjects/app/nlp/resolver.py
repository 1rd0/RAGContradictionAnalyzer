from __future__ import annotations

from collections import Counter
from typing import Any

from app.nlp.scoring import choose_by_delta, compute_score


class ConflictResolver:
    """Resolve claim conflicts into an explainable summary."""

    _MESSAGES = {
        "ru": {
            "claims_missing": "Утверждения не были извлечены",
            "conflicts": (
                "Обнаружены противоречивые утверждения в источниках. "
                "Для приоритизации используйте надежность источников и полноту цитирования."
            ),
            "no_conflicts": "В найденных релевантных данных явных противоречий не обнаружено.",
        },
        "en": {
            "claims_missing": "Claims were not extracted",
            "conflicts": (
                "Conflicting claims were detected across sources. "
                "Use source reliability and citation coverage to prioritize evidence."
            ),
            "no_conflicts": "No direct contradictions were detected in the retrieved evidence.",
        },
    }

    def __init__(
        self,
        settings_manager: Any | None = None,
        year_half_life: float = 6.0,
    ) -> None:
        self.settings_manager = settings_manager
        self.year_half_life = year_half_life

    @staticmethod
    def _pair_stats(nli_stats: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "pairs_total": int((nli_stats or {}).get("pairs_total", 0)),
            "pairs_compared": int((nli_stats or {}).get("pairs_compared", 0)),
            "pairs_skipped_prefilter": int((nli_stats or {}).get("pairs_skipped_prefilter", 0)),
            "method": str((nli_stats or {}).get("method", "none")),
        }

    def _active_scoring_settings(self) -> dict[str, Any]:
        if self.settings_manager is not None:
            snapshot = self.settings_manager.snapshot()
            return {
                "weights": snapshot["weights"],
                "delta": snapshot["delta"],
                "weights_source": snapshot["weights_source"],
                "weights_version": snapshot["weights_version"],
            }
        return {
            "weights": {
                "w_year": 0.33,
                "w_doc_type": 0.33,
                "w_authority": 0.34,
            },
            "delta": 0.1,
            "weights_source": "default",
            "weights_version": "inline-default",
        }

    @staticmethod
    def _make_version(weights: dict[str, float], delta: float) -> str:
        return (
            f"wY={weights.get('w_year', 0):.3f}|"
            f"wT={weights.get('w_doc_type', 0):.3f}|"
            f"wA={weights.get('w_authority', 0):.3f}|"
            f"d={float(delta):.3f}"
        )

    @staticmethod
    def _build_source_meta_map(
        source_metadatas: list[dict[str, Any]] | None,
        claims: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for item in source_metadatas or []:
            if not isinstance(item, dict):
                continue
            source_id = str(item.get("source_id", "")).strip()
            if source_id:
                out[source_id] = dict(item)

        for claim in claims:
            source_id = str(claim.get("source_id", "")).strip()
            if not source_id:
                continue
            if source_id not in out:
                out[source_id] = {
                    "source_id": source_id,
                    "source_title": claim.get("source_title", ""),
                    "source_url": claim.get("source_url", ""),
                }
            else:
                out[source_id].setdefault("source_title", claim.get("source_title", ""))
                out[source_id].setdefault("source_url", claim.get("source_url", ""))
        return out

    @staticmethod
    def _build_source_stats(
        claims: list[dict[str, Any]],
        contradictions: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        support_by_source = Counter(c.get("source_id") for c in claims if c.get("source_id"))
        conflict_by_source = Counter()

        for conflict in contradictions:
            a_source = conflict.get("claim_a", {}).get("source_id")
            b_source = conflict.get("claim_b", {}).get("source_id")
            if a_source:
                conflict_by_source[a_source] += 1
            if b_source:
                conflict_by_source[b_source] += 1

        source_stats: dict[str, dict[str, Any]] = {}
        for source_id, support in support_by_source.items():
            conflicts = conflict_by_source.get(source_id, 0)
            reliability = support / max(support + conflicts, 1)
            source_stats[source_id] = {
                "support_claims": int(support),
                "conflicts": int(conflicts),
                "reliability": round(reliability, 3),
            }
        return source_stats

    @staticmethod
    def _infer_pair_for_decision(
        contradictions: list[dict[str, Any]],
        scored_entries: list[dict[str, Any]],
    ) -> tuple[str | None, str | None]:
        if contradictions:
            first = contradictions[0]
            a = str(first.get("claim_a", {}).get("source_id", "")).strip()
            b = str(first.get("claim_b", {}).get("source_id", "")).strip()
            if a and b and a != b:
                return a, b
        if len(scored_entries) >= 2:
            return scored_entries[0]["source_id"], scored_entries[1]["source_id"]
        if len(scored_entries) == 1:
            return scored_entries[0]["source_id"], None
        return None, None

    def resolve(
        self,
        claims: list[dict[str, Any]],
        contradictions: list[dict[str, Any]],
        nli_stats: dict[str, Any] | None = None,
        output_language: str = "en",
        source_metadatas: list[dict[str, Any]] | None = None,
        override_weights: dict[str, float] | None = None,
        override_delta: float | None = None,
        override_weights_source: str | None = None,
    ) -> dict[str, Any]:
        lang = "ru" if str(output_language).strip().lower() == "ru" else "en"
        i18n = self._MESSAGES[lang]
        pair_stats = self._pair_stats(nli_stats)
        scoring_settings = self._active_scoring_settings()
        weights = dict(override_weights or scoring_settings["weights"])
        delta = float(scoring_settings["delta"] if override_delta is None else override_delta)
        weights_source = str(override_weights_source or scoring_settings["weights_source"])
        weights_version = (
            self._make_version(weights, delta)
            if override_weights is not None or override_delta is not None
            else scoring_settings["weights_version"]
        )

        if not claims:
            return {
                "summary": i18n["claims_missing"],
                "confidence": 0.0,
                "dominant_source": "unknown",
                "conflict_count": 0,
                "source_stats": {},
                "conflict_resolution": {
                    "decision": "both",
                    "delta": delta,
                    "weights": weights,
                    "weights_source": weights_source,
                    "weights_version": weights_version,
                    "pair": {"source_a": None, "source_b": None},
                    "scores_by_source": [],
                    "reasons": ["claims_missing"],
                    "uncertainties": ["no_claims"],
                },
                **pair_stats,
            }

        source_stats = self._build_source_stats(claims, contradictions)
        source_meta_map = self._build_source_meta_map(source_metadatas, claims)

        scored_entries: list[dict[str, Any]] = []
        uncertainties: list[str] = []
        for source_id, stats in source_stats.items():
            meta = dict(source_meta_map.get(source_id, {}))
            meta["source_id"] = source_id
            score_payload = compute_score(
                meta=meta,
                weights=weights,
                year_half_life=self.year_half_life,
            )
            entry = {
                "source_id": source_id,
                "source_title": str(meta.get("source_title", "")).strip(),
                "source_url": str(meta.get("source_url", "")).strip(),
                "source_year": score_payload["source_year"],
                "source_year_method": score_payload["source_year_method"],
                "doc_type": score_payload["doc_type"],
                "doc_type_method": score_payload["doc_type_method"],
                "authority": score_payload["authority"],
                "authority_method": score_payload["authority_method"],
                "authority_reason": score_payload["authority_reason"],
                "factors": score_payload["factors"],
                "contributions": score_payload["contributions"],
                "score": score_payload["score"],
                "support_claims": stats["support_claims"],
                "conflicts": stats["conflicts"],
                "reliability": stats["reliability"],
            }
            scored_entries.append(entry)

            if score_payload["source_year"] is None:
                uncertainties.append(f"{source_id}: missing_year")
            if score_payload["doc_type_method"] == "unknown":
                uncertainties.append(f"{source_id}: unknown_doc_type")
            if score_payload["authority_method"] == "unknown":
                uncertainties.append(f"{source_id}: unknown_authority")

        scored_entries.sort(key=lambda item: (item["score"], item["reliability"], item["support_claims"]), reverse=True)
        score_by_source = {item["source_id"]: item["score"] for item in scored_entries}

        source_a, source_b = self._infer_pair_for_decision(contradictions, scored_entries)
        decision = "no_conflict"
        diff = 0.0
        winner_source = scored_entries[0]["source_id"] if scored_entries else "unknown"
        reasons = [f"weights={weights}"]

        if contradictions:
            decision = "both"
            reasons.append(f"delta={delta}")
            reasons.append(f"pair=({source_a},{source_b})")

            if source_a and source_b and source_a in score_by_source and source_b in score_by_source:
                decision, diff = choose_by_delta(score_by_source[source_a], score_by_source[source_b], delta=delta)
                reasons.append(f"score_diff={round(diff, 6)}")
                if decision == "A":
                    winner_source = source_a
                elif decision == "B":
                    winner_source = source_b
            elif source_a and source_a in score_by_source:
                decision = "A"
                winner_source = source_a
                uncertainties.append("single_source_after_relevance_filter")
                reasons.append("score_diff=single_source")
            elif scored_entries:
                winner_source = scored_entries[0]["source_id"]
                uncertainties.append("no_pair_for_delta_decision")
                reasons.append("score_diff=missing_pair")
        else:
            reasons.append("no_conflicts_detected")

        if scored_entries:
            top = scored_entries[0]
            reasons.append(
                f"top_source={top['source_id']} score={top['score']} "
                f"(year={top['factors']['year']}, doc_type={top['factors']['doc_type']}, authority={top['factors']['authority']})"
            )

        conflict_ratio = len(contradictions) / max(len(claims), 1)
        confidence = max(0.2, min(0.95, 1.0 - conflict_ratio))
        if contradictions and source_a and source_b and source_a in score_by_source and source_b in score_by_source:
            confidence = max(0.2, min(0.99, confidence * (1.0 + min(abs(diff), 0.3))))
        if not contradictions:
            confidence = max(confidence, 0.9)

        summary = i18n["conflicts"] if contradictions else i18n["no_conflicts"]
        dominant_source = winner_source if winner_source != "unknown" else (
            scored_entries[0]["source_id"] if scored_entries else "unknown"
        )

        return {
            "summary": summary,
            "confidence": round(confidence, 3),
            "dominant_source": dominant_source,
            "conflict_count": len(contradictions),
            "source_stats": source_stats,
            "conflict_resolution": {
                "decision": decision,
                "delta": delta,
                "weights": weights,
                "weights_source": weights_source,
                "weights_version": weights_version,
                "pair": {"source_a": source_a, "source_b": source_b},
                "scores_by_source": scored_entries,
                "reasons": reasons,
                "uncertainties": sorted(set(uncertainties)),
            },
            **pair_stats,
        }
