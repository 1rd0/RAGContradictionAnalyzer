from __future__ import annotations

import json
from typing import Any

from app.utils.lang import resolve_output_language
from app.utils.llm import GroqChatClient


class AnswerGenerator:
    """Generate explainable final answer with citations."""

    def __init__(
        self,
        groq_api_key: str = "",
        groq_base_url: str = "https://api.groq.com/openai/v1",
        model: str = "llama-3.3-70b-versatile",
    ) -> None:
        self.model = model
        self.llm = GroqChatClient(
            api_key=groq_api_key,
            base_url=groq_base_url,
            model=model,
        )
        self.last_error = self.llm.last_error
        self.last_meta: dict[str, Any] = {
            "method": "none",
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "fallback_reason": self.last_error or "",
            "output_language": "en",
        }

    @property
    def llm_enabled(self) -> bool:
        return self.llm.enabled

    def _source_refs(self, retrieved_docs: list[dict[str, Any]]) -> list[str]:
        refs: list[str] = []
        for doc in retrieved_docs:
            meta = doc.get("metadata") or {}
            source_id = self._normalize_source_id(meta.get("source_id"))
            if source_id and f"[{source_id}]" not in refs:
                refs.append(f"[{source_id}]")
        return refs

    def _fallback_answer(
        self,
        question: str,
        retrieved_docs: list[dict[str, Any]],
        resolution: dict[str, Any],
        output_language: str = "en",
    ) -> str:
        source_chunks: list[str] = []
        for doc in retrieved_docs:
            meta = doc.get("metadata") or {}
            source_id = self._normalize_source_id(meta.get("source_id"))
            source_title = str(meta.get("source_title") or "unknown").strip()
            if source_id:
                chunk = f"{source_title} [{source_id}]"
            else:
                chunk = source_title
            if chunk not in source_chunks:
                source_chunks.append(chunk)
        source_list = ", ".join(source_chunks)
        if output_language == "ru":
            return (
                f"Вопрос: {question}. "
                f"Сводка: {resolution.get('summary', 'Недостаточно данных')}. "
                f"Источники: {source_list}."
            )
        return (
            f"Question: {question}. "
            f"Summary: {resolution.get('summary', 'Insufficient data')}. "
            f"Sources: {source_list}."
        )

    def _set_last_meta(self, method: str, fallback_reason: str = "", output_language: str = "en") -> None:
        self.last_meta = {
            "method": method,
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "fallback_reason": fallback_reason,
            "output_language": output_language,
        }

    @staticmethod
    def _normalize_source_id(value: Any) -> str:
        return str(value or "").strip()

    def _build_source_titles(
        self,
        retrieved_docs: list[dict[str, Any]],
        claims: list[dict[str, Any]],
    ) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for doc in retrieved_docs:
            meta = doc.get("metadata") or {}
            source_id = self._normalize_source_id(meta.get("source_id"))
            if not source_id:
                continue
            mapping[source_id] = str(meta.get("source_title") or source_id)
        for claim in claims:
            source_id = self._normalize_source_id(claim.get("source_id"))
            if not source_id:
                continue
            mapping.setdefault(source_id, str(claim.get("source_title") or source_id))
        return mapping

    @staticmethod
    def _collect_positions(
        contradictions: list[dict[str, Any]],
        claims: list[dict[str, Any]],
    ) -> dict[str, list[str]]:
        positions: dict[str, list[str]] = {}

        def _push(source_id: str, text: str) -> None:
            source_id = str(source_id or "").strip()
            text = str(text or "").strip()
            if not source_id or not text:
                return
            positions.setdefault(source_id, [])
            if text not in positions[source_id]:
                positions[source_id].append(text)

        for item in contradictions:
            claim_a = item.get("claim_a") or {}
            claim_b = item.get("claim_b") or {}
            _push(claim_a.get("source_id"), claim_a.get("claim"))
            _push(claim_b.get("source_id"), claim_b.get("claim"))

        for claim in claims:
            _push(claim.get("source_id"), claim.get("claim"))

        return positions

    @staticmethod
    def _find_score_entry(scores_by_source: list[dict[str, Any]], source_id: str) -> dict[str, Any] | None:
        source_id = str(source_id or "").strip()
        for item in scores_by_source:
            if str(item.get("source_id", "")).strip() == source_id:
                return item
        return None

    def _format_conflict_answer(
        self,
        question: str,
        retrieved_docs: list[dict[str, Any]],
        resolution: dict[str, Any],
        claims: list[dict[str, Any]],
        contradictions: list[dict[str, Any]],
        output_language: str = "en",
    ) -> str:
        lang = "ru" if str(output_language).strip().lower() == "ru" else "en"
        conflict_resolution = resolution.get("conflict_resolution") or {}
        decision = str(conflict_resolution.get("decision", "both")).strip().lower()
        pair = conflict_resolution.get("pair") or {}
        source_a = self._normalize_source_id(pair.get("source_a"))
        source_b = self._normalize_source_id(pair.get("source_b"))
        scores_by_source = list(conflict_resolution.get("scores_by_source") or [])
        weights = dict(conflict_resolution.get("weights") or {})
        delta = conflict_resolution.get("delta")
        uncertainties = list(conflict_resolution.get("uncertainties") or [])

        source_titles = self._build_source_titles(retrieved_docs, claims)
        positions = self._collect_positions(contradictions, claims)

        ordered_sources: list[str] = []
        for sid in [source_a, source_b]:
            if sid and sid not in ordered_sources:
                ordered_sources.append(sid)
        for item in scores_by_source:
            sid = self._normalize_source_id(item.get("source_id"))
            if sid and sid not in ordered_sources:
                ordered_sources.append(sid)
        if not ordered_sources:
            ordered_sources = list(positions.keys())

        preview_ids = ordered_sources[:2] if ordered_sources else []
        preview_lines: list[str] = []
        for sid in preview_ids:
            title = source_titles.get(sid, sid)
            claims_preview = positions.get(sid, [])
            if claims_preview:
                snippet = "; ".join(claims_preview[:2])
            else:
                snippet = "позиция не извлечена" if lang == "ru" else "position not extracted"
            if lang == "ru":
                preview_lines.append(f"{title} [{sid}]: {snippet}")
            else:
                preview_lines.append(f"{title} [{sid}]: {snippet}")

        winner_id = ""
        loser_id = ""
        if decision == "a":
            winner_id, loser_id = source_a, source_b
        elif decision == "b":
            winner_id, loser_id = source_b, source_a

        winner_score = self._find_score_entry(scores_by_source, winner_id) if winner_id else None
        loser_score = self._find_score_entry(scores_by_source, loser_id) if loser_id else None

        refs = [f"[{sid}]" for sid in ordered_sources if sid]
        refs_text = ", ".join(refs)

        if lang == "ru":
            lines = [
                f"По вопросу «{question}» обнаружены расхождения между источниками."
            ]
            if preview_lines:
                lines.append("Позиции источников:")
                lines.extend(preview_lines)

            if decision == "both":
                lines.append(
                    "По delta-rule разрыв приоритетов недостаточен, поэтому система возвращает обе позиции (both) "
                    "и маркирует неопределенность."
                )
            elif winner_id:
                winner_title = source_titles.get(winner_id, winner_id)
                lines.append(f"По delta-rule выбрана приоритетная версия источника {winner_title} [{winner_id}].")
                if winner_score and loser_score:
                    lines.append(
                        f"Score: {winner_id}={winner_score.get('score')} vs {loser_id}={loser_score.get('score')} "
                        f"(delta={delta})."
                    )
                if winner_score:
                    contrib = winner_score.get("contributions") or {}
                    lines.append(
                        "Вклад факторов победителя: "
                        f"year={contrib.get('year')}, doc_type={contrib.get('doc_type')}, "
                        f"authority={contrib.get('authority')}."
                    )

            lines.append(
                "Использованные веса: "
                f"w_year={weights.get('w_year')}, w_doc_type={weights.get('w_doc_type')}, "
                f"w_authority={weights.get('w_authority')}, delta={delta}."
            )
            if uncertainties:
                lines.append(f"Неопределенности: {', '.join(sorted(set(str(u) for u in uncertainties if u)))}.")
            lines.append(f"Сводка: {resolution.get('summary', 'Недостаточно данных')}.")
            if refs_text:
                lines.append(f"Источники: {refs_text}.")
            return " ".join(lines)

        lines = [f"Conflicting evidence was detected for the question '{question}'."]
        if preview_lines:
            lines.append("Source positions:")
            lines.extend(preview_lines)

        if decision == "both":
            lines.append(
                "By delta-rule, the priority gap is insufficient, so the system returns both positions "
                "and marks uncertainty."
            )
        elif winner_id:
            winner_title = source_titles.get(winner_id, winner_id)
            lines.append(f"By delta-rule, the prioritized version is {winner_title} [{winner_id}].")
            if winner_score and loser_score:
                lines.append(
                    f"Score: {winner_id}={winner_score.get('score')} vs {loser_id}={loser_score.get('score')} "
                    f"(delta={delta})."
                )
            if winner_score:
                contrib = winner_score.get("contributions") or {}
                lines.append(
                    "Winner factor contributions: "
                    f"year={contrib.get('year')}, doc_type={contrib.get('doc_type')}, "
                    f"authority={contrib.get('authority')}."
                )

        lines.append(
            "Applied weights: "
            f"w_year={weights.get('w_year')}, w_doc_type={weights.get('w_doc_type')}, "
            f"w_authority={weights.get('w_authority')}, delta={delta}."
        )
        if uncertainties:
            lines.append(f"Uncertainties: {', '.join(sorted(set(str(u) for u in uncertainties if u)))}.")
        lines.append(f"Summary: {resolution.get('summary', 'Insufficient data')}.")
        if refs_text:
            lines.append(f"Sources: {refs_text}.")
        return " ".join(lines)

    def generate(
        self,
        question: str,
        retrieved_docs: list[dict[str, Any]],
        resolution: dict[str, Any],
        claims: list[dict[str, Any]] | None = None,
        contradictions: list[dict[str, Any]] | None = None,
        output_language: str = "auto",
    ) -> str:
        lang = resolve_output_language(output_language, question)
        conflict_resolution = resolution.get("conflict_resolution") or {}
        decision = str(conflict_resolution.get("decision", "")).strip().lower()
        contradictions = contradictions or []
        claims = claims or []

        if decision == "disabled":
            self._set_last_meta(method="template_disabled", output_language=lang)
            return self._fallback_answer(question, retrieved_docs, resolution, output_language=lang)

        if contradictions:
            self._set_last_meta(method="template_conflict", output_language=lang)
            return self._format_conflict_answer(
                question=question,
                retrieved_docs=retrieved_docs,
                resolution=resolution,
                claims=claims,
                contradictions=contradictions,
                output_language=lang,
            )

        if not self.llm_enabled:
            fallback_reason = self.last_error or "llm_unavailable"
            self._set_last_meta(method="fallback", fallback_reason=fallback_reason, output_language=lang)
            return self._fallback_answer(question, retrieved_docs, resolution, output_language=lang)

        sources_payload = [
            {
                "source_id": d.get("metadata", {}).get("source_id"),
                "source_title": d.get("metadata", {}).get("source_title"),
                "source_url": d.get("metadata", {}).get("source_url", ""),
                "chunk_id": d.get("metadata", {}).get("chunk_id"),
                "score": d.get("score", 0.0),
                "snippet": d.get("text", "")[:300],
            }
            for d in retrieved_docs
        ]

        payload = {
            "question": question,
            "resolution": resolution,
            "claims": claims,
            "contradictions": contradictions,
            "sources": sources_payload,
        }

        prompt = (
            "Write a concise answer with explicit evidence grounding. "
            "If contradictions exist, explain them using the provided conflict_resolution fields. "
            "Only pick one side when conflict_resolution.decision is A or B. "
            "If decision is both, explicitly state that evidence is inconclusive and do not pick a winner. "
            "Use only claims and sources from Input JSON. "
            "Do not infer from missing or unrelated domains. "
            f"Answer strictly in {'Russian' if lang == 'ru' else 'English'}. "
            "Always reference source_id values inline.\n\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=True)}"
        )

        system_prompt = (
            "You are a careful RAG assistant. "
            f"Output language: {'Russian' if lang == 'ru' else 'English'}. "
            "Cite source_id values in the answer."
        )

        output, err = self.llm.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.2,
            max_tokens=500,
        )
        if err:
            self.last_error = err
            self._set_last_meta(method="fallback", fallback_reason=err, output_language=lang)
            return self._fallback_answer(question, retrieved_docs, resolution, output_language=lang)

        clean = output.strip()
        if clean:
            refs = self._source_refs(retrieved_docs)
            if refs and not any(ref in clean for ref in refs):
                clean = clean.rstrip()
                if clean and clean[-1] not in ".!?":
                    clean += "."
                if lang == "ru":
                    clean = f"{clean} Источники: {', '.join(refs)}."
                else:
                    clean = f"{clean} Sources: {', '.join(refs)}."
            self.last_error = ""
            self._set_last_meta(method="llm", output_language=lang)
            return clean

        self.last_error = "llm_empty_answer"
        self._set_last_meta(method="fallback", fallback_reason=self.last_error, output_language=lang)
        return self._fallback_answer(question, retrieved_docs, resolution, output_language=lang)
