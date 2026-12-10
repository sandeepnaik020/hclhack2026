"""LLM adapter interface + the JSON schema every provider must return."""
from __future__ import annotations

from pydantic import BaseModel, Field


class LLMStep(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)


class LLMPath(BaseModel):
    title: str
    steps: list[LLMStep] = Field(default_factory=list)


class LLMAnswer(BaseModel):
    insufficient_evidence: bool = False
    reason: str = ""
    paths: list[LLMPath] = Field(default_factory=list)


class LLMError(Exception):
    pass


class LLMClient:
    name = "base"
    model = ""

    def generate(self, system: str, user: str, timeout_s: float) -> LLMAnswer:
        raise NotImplementedError
