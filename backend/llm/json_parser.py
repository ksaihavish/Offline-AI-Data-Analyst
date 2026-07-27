"""JSON parsing utilities for LLM responses."""

import json
import re
from typing import Any

from backend.llm.exceptions import LLMParseError


def extract_json(text: str) -> dict[str, Any] | list[Any]:
    """Extract and parse JSON from a raw LLM response.

    Handles common LLM failure modes:
    - Markdown fences (```json ... ``` or bare ```)
    - Preamble text before the JSON object/array
    - Trailing text after the JSON object/array
    - Single-quoted keys

    Raises:
        LLMParseError: If no valid JSON can be extracted.
    """
    if not text:
        raise LLMParseError("Empty response from LLM.")

    # 1. Strip markdown fences
    text = re.sub(r"^```json\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^```\s*$", "", text, flags=re.MULTILINE)
    text = text.strip()

    # 2. Slice preamble and trailing text
    first_brace = text.find("{")
    first_bracket = text.find("[")

    start_idx = -1
    if first_brace != -1 and first_bracket != -1:
        start_idx = min(first_brace, first_bracket)
    elif first_brace != -1:
        start_idx = first_brace
    elif first_bracket != -1:
        start_idx = first_bracket

    if start_idx == -1:
        raise LLMParseError("No JSON object or array found in response.")

    last_brace = text.rfind("}")
    last_bracket = text.rfind("]")

    end_idx = -1
    if last_brace != -1 and last_bracket != -1:
        end_idx = max(last_brace, last_bracket)
    elif last_brace != -1:
        end_idx = last_brace
    elif last_bracket != -1:
        end_idx = last_bracket

    if end_idx < start_idx:
        raise LLMParseError("Mismatched or missing closing brackets/braces.")

    json_str = text[start_idx : end_idx + 1]

    # 3. Handle single-quoted keys and values
    # Replace single quotes wrapping keys: 'key': -> "key":
    json_str = re.sub(r"\'(.*?)\'\s*:", r'"\1":', json_str)
    # Replace single quotes wrapping values: : 'value' -> : "value"
    # We only match values ending with , or } or ] or whitespace
    json_str = re.sub(r":\s*\'(.*?)\'\s*(?=[,}])", r': "\1"', json_str)

    # 4. Parse JSON
    try:
        data = json.loads(json_str)
        if isinstance(data, (dict, list)):
            return data
        raise LLMParseError("JSON parsed successfully but is not a dict or list.")
    except json.JSONDecodeError as e:
        raise LLMParseError(f"Failed to decode JSON after extraction: {e}") from e
