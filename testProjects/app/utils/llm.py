from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request


class GroqChatClient:
    """Groq chat-completions client with OpenAI-compat and raw HTTP fallback."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.groq.com/openai/v1",
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.base_url = (base_url or "").strip() or "https://api.groq.com/openai/v1"
        self._groq_sdk_base_url, self._openai_base_url = self._normalize_base_urls(self.base_url)
        self.user_agent = os.getenv("GROQ_HTTP_USER_AGENT", "curl/8.5.0")

        self.provider = "none"
        self.last_error = ""
        self._groq_client: Any | None = None
        self._openai_client: Any | None = None
        self._raw_http_enabled = False

        if not self.api_key:
            self.last_error = "GROQ_API_KEY is empty"
            return

        self._init_clients()

    def _normalize_base_urls(self, base_url: str) -> tuple[str, str]:
        base = base_url.strip().rstrip("/")
        if not base:
            base = "https://api.groq.com/openai/v1"

        if base.endswith("/openai/v1"):
            groq_base = base[: -len("/openai/v1")] or "https://api.groq.com"
            return groq_base, base

        if base.endswith("/openai"):
            groq_base = base[: -len("/openai")] or "https://api.groq.com"
            return groq_base, f"{base}/v1"

        return base, f"{base}/openai/v1"

    @property
    def enabled(self) -> bool:
        return (
            self._groq_client is not None
            or self._openai_client is not None
            or self._raw_http_enabled
        )

    def _init_clients(self) -> None:
        # Preferred path: official Groq SDK.
        try:
            from groq import Groq

            try:
                self._groq_client = Groq(api_key=self.api_key, base_url=self._groq_sdk_base_url)
            except TypeError:
                # Older SDK versions may not expose base_url in constructor.
                self._groq_client = Groq(api_key=self.api_key)

            self.provider = "groq_sdk"
            self.last_error = ""
            return
        except Exception as exc:
            self.last_error = f"groq_sdk_init_failed: {exc}"

        # Fallback path: OpenAI-compatible client pointed to Groq base URL.
        try:
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=self.api_key, base_url=self._openai_base_url)
            self.provider = "openai_compat"
            self.last_error = ""
            return
        except Exception as exc:
            self.last_error = f"{self.last_error}; openai_compat_init_failed: {exc}"

        # Final fallback: direct HTTP call to Groq OpenAI-compatible endpoint.
        self._raw_http_enabled = True
        self.provider = "raw_http"
        self.last_error = ""

    def _extract_content(self, raw_content: Any) -> str:
        if isinstance(raw_content, str):
            return raw_content.strip()

        if isinstance(raw_content, list):
            parts: list[str] = []
            for item in raw_content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(str(text))
            return "\n".join(parts).strip()

        return ""

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> tuple[str, str | None]:
        if not self.enabled:
            return "", self.last_error or "client_not_initialized"

        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        if self._groq_client is not None:
            try:
                response = self._groq_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=max(1e-8, min(temperature, 2.0)),
                    max_tokens=max_tokens,
                )
                content = self._extract_content(response.choices[0].message.content)
                if content:
                    return content, None
                return "", "empty_content_from_groq"
            except Exception as exc:
                return "", f"groq_chat_error: {exc}"

        if self._openai_client is not None:
            try:
                response = self._openai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=max(1e-8, min(temperature, 2.0)),
                    max_tokens=max_tokens,
                )
                content = self._extract_content(response.choices[0].message.content)
                if content:
                    return content, None
                return "", "empty_content_from_openai_compat"
            except Exception as exc:
                return "", f"openai_compat_chat_error: {exc}"

        if self._raw_http_enabled:
            endpoint = f"{self._openai_base_url.rstrip('/')}/chat/completions"
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": max(1e-8, min(temperature, 2.0)),
                "max_tokens": max_tokens,
            }
            req = request.Request(
                url=endpoint,
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": self.user_agent,
                },
            )
            try:
                with request.urlopen(req, timeout=45) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                content = self._extract_content(
                    parsed.get("choices", [{}])[0].get("message", {}).get("content", "")
                )
                if content:
                    return content, None
                return "", "empty_content_from_raw_http"
            except error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                return "", f"raw_http_chat_error: {exc.code} {body[:400]}"
            except Exception as exc:
                return "", f"raw_http_chat_error: {exc}"

        return "", "no_llm_client_available"
