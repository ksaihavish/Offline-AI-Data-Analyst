"""Tests for the LLM layer."""

import httpx
import pytest

from backend.config.settings import Settings
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.llm.client import OllamaClient
from backend.llm.exceptions import BudgetExceededError, LLMParseError, LLMTimeoutError
from backend.llm.json_parser import extract_json


class FakeLLMClient(BaseLLMClient):
    """Fake LLM client for tests."""

    def __init__(self, settings: Settings, response: str = ""):
        self.settings = settings
        self._call_count = 0
        self.mock_response = response

    def get_call_count(self) -> int:
        return self._call_count

    def reset_call_count(self) -> None:
        self._call_count = 0

    def _check_budget(self) -> None:
        if self._call_count >= self.settings.max_llm_calls:
            raise BudgetExceededError("Budget exceeded")

    async def generate(self, prompt: str, system: str | None = None) -> str:
        self._check_budget()
        self._call_count += 1
        return self.mock_response

    async def generate_json(self, prompt: str, system: str | None = None) -> dict:
        raw = await self.generate(prompt, system)
        return extract_json(raw)


def test_extract_json_markdown_fences():
    """Test extracting JSON from standard markdown fences."""
    text = '```json\n{"a": 1}\n```'
    result = extract_json(text)
    assert result == {"a": 1}


def test_extract_json_bare_fences():
    """Test extracting JSON from bare markdown fences."""
    text = '```\n{"b": 2}\n```'
    result = extract_json(text)
    assert result == {"b": 2}


def test_extract_json_preamble():
    """Test extracting JSON with preamble text."""
    text = 'Here is the JSON you requested:\n{"c": 3}'
    result = extract_json(text)
    assert result == {"c": 3}


def test_extract_json_trailing():
    """Test extracting JSON with trailing text."""
    text = '{"d": 4}\nHope this helps!'
    result = extract_json(text)
    assert result == {"d": 4}


def test_extract_json_single_quotes():
    """Test extracting JSON with single-quoted keys."""
    text = "{'e': 5, 'f': \"val\"}"
    result = extract_json(text)
    assert result == {"e": 5, "f": "val"}


def test_extract_json_invalid():
    """Test that invalid JSON raises LLMParseError."""
    text = "Just some text, no brackets."
    with pytest.raises(LLMParseError):
        extract_json(text)


@pytest.mark.asyncio
async def test_budget_exceeded(mocker):
    """Test that making more than MAX_LLM_CALLS raises BudgetExceededError."""
    settings = Settings(max_llm_calls=2)
    client = OllamaClient(settings)

    # Mock httpx.AsyncClient.post to succeed
    mock_response = mocker.Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"response": "{}"}
    mocker.patch("httpx.AsyncClient.post", return_value=mock_response)

    await client.generate("1")
    await client.generate("2")

    with pytest.raises(BudgetExceededError):
        await client.generate("3")


@pytest.mark.asyncio
async def test_timeout_handling(mocker):
    """Test that a timeout raises LLMTimeoutError and is not retried."""
    settings = Settings()
    client = OllamaClient(settings)

    # Mock httpx.AsyncClient.post to raise TimeoutException
    mocker.patch("httpx.AsyncClient.post", side_effect=httpx.TimeoutException("timeout"))

    with pytest.raises(LLMTimeoutError):
        await client.generate("test")

    # Ensure it only tried once (no retries)
    assert client.get_call_count() == 1
