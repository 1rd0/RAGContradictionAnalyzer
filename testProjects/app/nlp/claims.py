from __future__ import annotations

from typing import Any

from app.utils.llm import GroqChatClient
from app.utils.text import parse_json_payload, split_sentences


class ClaimExtractor:
    """Extract claim candidates from documents using Groq when available."""

    def __init__(
        self,
        groq_api_key: str = "",
        groq_base_url: str = "https://api.groq.com/openai/v1",
        model: str = "llama-3.3-70b-versatile",
        max_claims_per_doc: int = 4,
    ) -> None:
        self.model = model
        self.max_claims_per_doc = max_claims_per_doc
        self.llm = GroqChatClient(
            api_key=groq_api_key,
            base_url=groq_base_url,
            model=model,
        )
        self.last_error = self.llm.last_error
        self.last_stats: dict[str, Any] = {
            "method": "none",
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "docs_total": 0,
            "docs_llm": 0,
            "docs_heuristic": 0,
            "claims_total": 0,
        }

    @property
    def llm_enabled(self) -> bool:
        return self.llm.enabled

    def _extract_with_llm(self, text: str) -> list[str]:
        if not self.llm_enabled:
            return []

        prompt = (
            "Extract up to "
            f"{self.max_claims_per_doc} "
            "atomic factual claims from the text. "
            "Return strict JSON array of strings and nothing else.\n\n"
            f"Text:\n{text[:6000]}"
        )

        system_prompt = (
            "You are an information extraction engine. "
            "Output strict JSON only."
        )

        raw, err = self.llm.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=500,
        )
        if err:
            self.last_error = err
            return []

        payload = parse_json_payload(raw)
        if isinstance(payload, list):
            self.last_error = ""
            claims = [str(item).strip() for item in payload if str(item).strip()]
            return claims[: self.max_claims_per_doc]

        self.last_error = "llm_claims_json_parse_failed"
        return []

    def _extract_heuristic(self, text: str) -> list[str]:
        sentences = split_sentences(text)
        return sentences[: self.max_claims_per_doc]

    def extract_from_documents(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        claims: list[dict[str, Any]] = []
        docs_llm = 0
        docs_heuristic = 0

        for doc in docs:
            text = doc.get("text", "")
            llm_claims = self._extract_with_llm(text)
            selected_claims = llm_claims or self._extract_heuristic(text)
            method = "groq_chat" if llm_claims else "heuristic"
            if llm_claims:
                docs_llm += 1
            else:
                docs_heuristic += 1

            for sentence in selected_claims:
                claims.append(
                    {
                        "claim": sentence,
                        "source_id": doc.get("metadata", {}).get("source_id"),
                        "source_title": doc.get("metadata", {}).get("source_title"),
                        "source_url": doc.get("metadata", {}).get("source_url", ""),
                        "chunk_id": doc.get("metadata", {}).get("chunk_id"),
                        "retrieval_score": doc.get("score", 0.0),
                        "method": method,
                        "provider": self.llm.provider if method == "groq_chat" else "none",
                        "model": self.model if method == "groq_chat" else "",
                    }
                )

        agg_method = "none"
        if docs_llm and docs_heuristic:
            agg_method = "hybrid"
        elif docs_llm:
            agg_method = "groq_chat"
        elif docs_heuristic:
            agg_method = "heuristic"

        self.last_stats = {
            "method": agg_method,
            "provider": self.llm.provider,
            "model": self.model,
            "llm_enabled": self.llm_enabled,
            "docs_total": len(docs),
            "docs_llm": docs_llm,
            "docs_heuristic": docs_heuristic,
            "claims_total": len(claims),
            "last_error": self.last_error or "",
        }

        return claims
