"""Shared OpenAI-compatible client wrapper for sub-agents."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Sequence

from openai import OpenAI

from config.settings import LLM_CONFIG


class LLMClient:
    """Thin wrapper around OpenAI SDK with safe fallbacks."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.api_key = (api_key or LLM_CONFIG.api_key).strip()
        self.base_url = _normalize_base_url(base_url or LLM_CONFIG.base_url)
        self.model_name = (model_name or LLM_CONFIG.model_name).strip()
        self.timeout_seconds = timeout_seconds or LLM_CONFIG.timeout_seconds
        self.enabled = bool(self.api_key and self.base_url and self.model_name)
        self._client = (
            OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            )
            if self.enabled
            else None
        )

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str | None:
        """Send a non-streaming chat completion request."""
        if not self.enabled or self._client is None:
            return None

        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=list(messages),
                stream=False,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception:
            return None

        message = response.choices[0].message.content if response.choices else None
        return (message or "").strip() or None

    def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> Iterator[str] | None:
        """Stream chat completion chunks as text deltas."""
        if not self.enabled or self._client is None:
            return None

        try:
            stream = self._client.chat.completions.create(
                model=self.model_name,
                messages=list(messages),
                stream=True,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception:
            return None

        def _iterator() -> Iterator[str]:
            try:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    text = getattr(delta, "content", None)
                    if text:
                        yield text
            except Exception:
                return

        return _iterator()

    @staticmethod
    def parse_float(text: str | None) -> float | None:
        """Parse a probability-like float from text."""
        if not text:
            return None
        try:
            value = float(text.strip())
        except ValueError:
            return None
        return max(0.0, min(1.0, value))

    @staticmethod
    def parse_path_json(text: str | None) -> list[str] | None:
        """Parse `{"path": [...]}` or plain list from model output."""
        if not text:
            return None
        raw = text.strip()

        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError:
            # Try extracting the first JSON object/array payload.
            start_obj = raw.find("{")
            end_obj = raw.rfind("}")
            if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
                try:
                    parsed = json.loads(raw[start_obj : end_obj + 1])
                except json.JSONDecodeError:
                    parsed = None
            else:
                start_arr = raw.find("[")
                end_arr = raw.rfind("]")
                if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
                    try:
                        parsed = json.loads(raw[start_arr : end_arr + 1])
                    except json.JSONDecodeError:
                        parsed = None
                else:
                    parsed = None

        if parsed is None:
            return None
        if isinstance(parsed, dict):
            path = parsed.get("path")
        else:
            path = parsed

        if not isinstance(path, list):
            return None
        return [str(item) for item in path if str(item).strip()]


def _normalize_base_url(url: str) -> str:
    """Normalize provider URL for OpenAI SDK base_url field."""
    clean = url.strip().rstrip("/")
    suffix = "/chat/completions"
    if clean.endswith(suffix):
        clean = clean[: -len(suffix)]
    return clean
