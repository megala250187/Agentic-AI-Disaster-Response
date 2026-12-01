"""Secure Gemini API client with structured JSON output and automatic fallback."""

import json
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.domain.incidents import AssessmentSource

T = TypeVar("T", bound=BaseModel)


class GeminiStructuredClient:
    """Wrapper around google-genai that never leaks API keys and fails safe to fallback."""

    def __init__(self, *, api_key: str = "", model: str = "gemini-2.5-flash") -> None:
        self._api_key = api_key.strip()
        self._model = model

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> tuple[T | None, AssessmentSource, str | None]:
        """Call Gemini for structured output; return (None, RULE_FALLBACK, reason) on outage."""
        if not self._api_key:
            return None, AssessmentSource.RULE_FALLBACK, "GEMINI_API_KEY not configured"

        try:
            client = genai.Client(api_key=self._api_key)
            response = client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=0.2,
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                return None, AssessmentSource.RULE_FALLBACK, "Empty Gemini response"
            parsed = response_schema.model_validate(json.loads(raw_text))
            return parsed, AssessmentSource.GEMINI_AI, None
        except Exception as exc:
            # Never propagate raw exception details that might contain request/auth context
            return (
                None,
                AssessmentSource.RULE_FALLBACK,
                f"Gemini unavailable ({type(exc).__name__}); using deterministic fallback.",
            )
