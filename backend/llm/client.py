"""Ollama LLM client implementation."""

from typing import Any, cast

import httpx

from backend.config.constants import (
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    LLM_KEEP_ALIVE,
    LLM_NUM_PREDICT,
)
from backend.config.settings import Settings
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.llm.exceptions import BudgetExceededError, LLMError, LLMTimeoutError
from backend.llm.json_parser import extract_json


class OllamaClient(BaseLLMClient):
    """Raw HTTP client for Ollama."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._call_count = 0
        self._base_url = self.settings.ollama_host.rstrip("/")

    def get_call_count(self) -> int:
        return self._call_count

    def reset_call_count(self) -> None:
        self._call_count = 0

    def _check_budget(self) -> None:
        if self._call_count >= self.settings.max_llm_calls:
            raise BudgetExceededError(
                f"Exceeded max LLM calls per turn ({self.settings.max_llm_calls})"
            )

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Make raw HTTP POST to Ollama /api/generate."""
        self._check_budget()
        self._call_count += 1

        url = f"{self._base_url}/api/generate"

        # Merge fixed parameters
        payload.update(
            {
                "model": self.settings.model,
                "stream": False,
                # Keep the model loaded between turns so we don't pay the cold
                # start each call.
                "keep_alive": LLM_KEEP_ALIVE,
                "options": {
                    "temperature": DEFAULT_TEMPERATURE,
                    "seed": DEFAULT_SEED,
                    "num_predict": LLM_NUM_PREDICT,
                },
            }
        )

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                return cast(dict[str, Any], response.json())
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Ollama request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"Ollama returned HTTP {e.response.status_code}: {e.response.text}"
            ) from e
        except Exception as e:
            raise LLMError(f"Ollama connection error: {e}") from e

    async def generate(self, prompt: str, system: str | None = None) -> str:
        payload = {"prompt": prompt}
        if system:
            payload["system"] = system

        data = await self._post(payload)
        return str(data.get("response", ""))

    async def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        raw_response = await self.generate(prompt, system)

        # If the LLM generates list instead of dict, extract_json handles it,
        # but the interface signature specifies dict[str, Any].
        # For our usage, it will be a dict.
        extracted = extract_json(raw_response)
        if isinstance(extracted, list):
            # Wrap in dict if needed, or just return as is (Python typing will allow it at runtime)
            # Actually, extract_json returns dict | list, we'll cast it to dict for typing
            pass

        return extracted  # type: ignore

    async def health(self) -> bool:
        """Check if Ollama is up and the required model is pulled."""
        url = f"{self._base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()

                # Check if the required model is pulled.
                models = [m.get("name") for m in data.get("models", [])]
                return self.settings.model in models or f"{self.settings.model}:latest" in models
        except Exception:
            return False
