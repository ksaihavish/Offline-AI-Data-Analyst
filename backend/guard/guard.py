"""Summary Guard to police LLM summaries against numeric hallucinations."""

import re
from typing import Any

from backend.summarizer.exceptions import InventedNumberError

# Regex to capture:
# - Standard numbers with commas: 1,234.5
# - Metric suffix: 1.2k, 12m
# - Scientific notation: 1.23e3
_NUMERIC_TOKEN_PATTERN = re.compile(r"\b\d+(?:\,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+|[kKmMgG])?\b")

_YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")


def parse_numeric_token(token: str) -> float:
    """Parse a numeric token string into a float, resolving suffixes/notation."""
    token = token.lower().replace(",", "")
    if token.endswith("k"):
        return float(token[:-1]) * 1_000.0
    elif token.endswith("m"):
        return float(token[:-1]) * 1_000_000.0
    elif token.endswith("g") or token.endswith("b"):
        return float(token[:-1]) * 1_000_000_000.0
    return float(token)


class SummaryGuard:
    """Enforces that all numbers in the LLM text exist in the results or a whitelist."""

    def __init__(self, tolerance: float = 0.03):
        self.tolerance = tolerance

    def _extract_all_numbers(self, obj: Any) -> set[float]:
        """Deep extract all numbers from any result object/list/dict."""
        numbers = set()

        if isinstance(obj, (int, float)):
            # Ignore nan
            if not isinstance(obj, float) or obj == obj:  # obj == obj is False only for NaN
                numbers.add(float(obj))
        elif isinstance(obj, str):
            # If string is numeric
            try:
                numbers.add(float(obj.replace(",", "")))
            except ValueError:
                # Extract any embedded years in strings as well
                for match in _YEAR_PATTERN.finditer(obj):
                    numbers.add(float(match.group()))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                numbers.update(self._extract_all_numbers(k))
                numbers.update(self._extract_all_numbers(v))
        elif isinstance(obj, list):
            for item in obj:
                numbers.update(self._extract_all_numbers(item))

        return numbers

    def validate(self, text: str, result_data: Any) -> None:
        """Validate all numeric tokens in the text against result_data and whitelist."""
        # 1. Gather all result numbers
        result_numbers = self._extract_all_numbers(result_data)

        # 2. Extract years present in the results to add to whitelist
        data_str = str(result_data)
        years_in_data = {float(m.group()) for m in _YEAR_PATTERN.finditer(data_str)}

        # 3. Explicit whitelist: ordinals/indices + years in data
        whitelist = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}
        whitelist.update(years_in_data)

        # 4. Extract numeric tokens from the summary text
        tokens = _NUMERIC_TOKEN_PATTERN.findall(text)

        for token in tokens:
            try:
                val = parse_numeric_token(token)
            except ValueError:
                continue

            # Year-like number check: must be in years_in_data exactly
            if 1900 <= val <= 2100 and val == int(val):
                if val not in years_in_data:
                    raise InventedNumberError(
                        f"Year '{token}' (parsed as {val}) is not present in results."
                    )
                continue

            # Check if val matches whitelist exactly
            if val in whitelist:
                continue

            # Check if val matches any result number within tolerance
            matched = False
            for r_num in result_numbers:
                diff = abs(val) if r_num == 0 else abs(val - r_num) / abs(r_num)

                if diff <= self.tolerance:
                    matched = True
                    break

            if not matched:
                raise InventedNumberError(
                    f"Number '{token}' (parsed as {val}) is an orphan "
                    "and not found in results or whitelist."
                )
