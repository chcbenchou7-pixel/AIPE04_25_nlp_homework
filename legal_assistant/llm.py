from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = 180.0


def splash_config() -> LLMConfig:
    return LLMConfig(
        base_url=os.getenv("SPLASH_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key=os.getenv("SPLASH_API_KEY", "splash-local"),
        model=os.getenv("SPLASH_MODEL", ""),  # empty => auto-detect
        timeout=float(os.getenv("SPLASH_TIMEOUT", "180")),
    )


def lora_config() -> LLMConfig:
    return LLMConfig(
        base_url=os.getenv("LORA_BASE_URL", "http://127.0.0.1:8080/v1"),
        api_key=os.getenv("LORA_API_KEY", "mlx-local"),
        model=os.getenv("LORA_MODEL", ""),  # empty => auto-detect
        timeout=float(os.getenv("LORA_TIMEOUT", "120")),
    )


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=config.timeout)
        self._resolved_model: str | None = config.model or None

    @property
    def model(self) -> str:
        if self._resolved_model:
            return self._resolved_model
        self._resolved_model = self.detect_model() or "default"
        return self._resolved_model

    def detect_model(self) -> str | None:
        try:
            models = self.client.models.list()
            data = getattr(models, "data", None) or []
            if not data:
                return None
            # prefer non-alias id that looks like a real model id
            for m in data:
                mid = getattr(m, "id", "")
                if mid and "/" in mid:
                    return mid
            return getattr(data[0], "id", None)
        except Exception:
            return None

    def health(self) -> dict[str, Any]:
        try:
            model = self.detect_model()
            return {"ok": bool(model), "model": model, "base_url": self.config.base_url}
        except Exception as e:
            return {"ok": False, "error": str(e), "base_url": self.config.base_url}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1200,
        reasoning_effort: str | None = "none",
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Splash supports reasoning_effort; disable by default for speed/reliability.
        if reasoning_effort is not None:
            kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        text = msg.content or ""
        # Some backends put answer in content but may include think tags.
        if "</think>" in text:
            text = text.split("</think>")[-1]
        # Fallback: if content empty but reasoning_content exists, don't leak reasoning.
        if not text.strip():
            reasoning = getattr(msg, "reasoning_content", None) or ""
            if reasoning:
                # last resort: return empty-ish marker rather than leaking chain-of-thought
                text = ""
        return text.strip()
