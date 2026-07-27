"""Utility for loading and caching prompt templates."""

from backend.config.constants import BASE_DIR

PROMPTS_DIR = BASE_DIR / "backend" / "llm" / "prompts"
_CACHE: dict[str, str] = {}


def load_prompt(name: str) -> str:
    """Load a prompt template from disk and cache it in memory.

    Args:
        name: The name of the prompt (without .txt extension).

    Returns:
        The content of the prompt file.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    if name in _CACHE:
        return _CACHE[name]

    prompt_path = PROMPTS_DIR / f"{name}.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    content = prompt_path.read_text(encoding="utf-8")
    _CACHE[name] = content
    return content
