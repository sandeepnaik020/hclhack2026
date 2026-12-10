"""Concrete LLM clients. Pick one with LLM_PROVIDER in .env: none | gemini | ollama.
The model name is never guessed: set GEMINI_MODEL or OLLAMA_MODEL to an ID that exists for you."""
from __future__ import annotations

import json
import logging

import httpx

from .. import config
from .base import LLMAnswer, LLMClient, LLMError

log = logging.getLogger("llm")


class NoneClient(LLMClient):
    """No LLM: the recommender builds steps straight from the evidence text."""
    name = "none"


class GeminiClient(LLMClient):
    """Google Gemini via the google-genai SDK, with a JSON response schema."""
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        if not api_key or not model:
            raise LLMError("GEMINI_API_KEY and GEMINI_MODEL must both be set")
        from google import genai  # imported only when this provider is used

        self.model = model
        self._genai = genai
        self._client = genai.Client(api_key=api_key)

    def generate(self, system, user, timeout_s):
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=config.LLM_TEMPERATURE,
            response_mime_type="application/json",
            response_schema=LLMAnswer,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        try:
            resp = self._client.models.generate_content(model=self.model, contents=user, config=cfg)
        except Exception as e:  # network, quota, auth
            raise LLMError(f"Gemini call failed: {e}") from e
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, LLMAnswer):
            return parsed
        try:
            return LLMAnswer.model_validate_json(resp.text)
        except Exception as e:
            raise LLMError(f"Gemini returned invalid JSON: {e}") from e


class OllamaClient(LLMClient):
    """Local model through Ollama's /api/chat with a JSON schema in 'format'."""
    name = "ollama"

    def __init__(self, url: str, model: str):
        if not model:
            raise LLMError("OLLAMA_MODEL must be set")
        self.url = url.rstrip("/")
        self.model = model

    def generate(self, system, user, timeout_s):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": LLMAnswer.model_json_schema(),
            "stream": False,
            "options": {"temperature": config.LLM_TEMPERATURE},
        }
        try:
            r = httpx.post(f"{self.url}/api/chat", json=body, timeout=timeout_s)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        except Exception as e:
            raise LLMError(f"Ollama call failed: {e}") from e
        try:
            return LLMAnswer.model_validate(json.loads(content))
        except Exception as e:
            raise LLMError(f"Ollama returned invalid JSON: {e}") from e


def make_client() -> LLMClient:
    p = config.LLM_PROVIDER
    try:
        if p == "gemini":
            return GeminiClient(config.GEMINI_API_KEY, config.GEMINI_MODEL)
        if p == "ollama":
            return OllamaClient(config.OLLAMA_URL, config.OLLAMA_MODEL)
    except Exception as e:
        log.warning("LLM provider %r unavailable (%s); falling back to 'none'", p, e)
    return NoneClient()
