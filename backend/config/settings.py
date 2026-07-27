"""Pydantic-based application settings.

Loads from environment variables and .env file.
Validates on load — fails loudly on invalid values.
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    ollama_host: Annotated[
        str,
        Field(
            default="http://127.0.0.1:11434",
            description="Ollama server URL (only localhost allowed)",
        ),
    ]
    model: Annotated[
        str,
        Field(
            default="llama3.1:8b",
            description="Ollama model name",
        ),
    ]
    max_llm_calls: Annotated[
        int,
        Field(
            default=2,
            ge=1,
            le=10,
            description="Maximum LLM calls per turn",
        ),
    ]
    cache_dir: Annotated[
        Path,
        Field(
            default=Path("./.cache"),
            description="Directory for diskcache storage",
        ),
    ]
    dataset_dir: Annotated[
        Path,
        Field(
            default=Path("./datasets"),
            description="Directory for user datasets",
        ),
    ]
    max_rows: Annotated[
        int,
        Field(
            default=2_000_000,
            ge=1,
            le=50_000_000,
            description="Maximum rows to load from a dataset",
        ),
    ]
    memory_limit_gb: Annotated[
        int,
        Field(
            default=4,
            ge=1,
            le=64,
            description="Memory limit in GB for data operations",
        ),
    ]

    @field_validator("ollama_host")
    @classmethod
    def validate_localhost_only(cls, v: str) -> str:
        """Ensure we only connect to localhost."""
        allowed_prefixes = (
            "http://127.0.0.1",
            "http://localhost",
            "http://[::1]",
        )
        if not v.startswith(allowed_prefixes):
            msg = f"Only localhost connections allowed, got: {v}"
            raise ValueError(msg)
        return v

    @field_validator("model")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        """Ensure model name is non-empty."""
        if not v.strip():
            msg = "Model name cannot be empty"
            raise ValueError(msg)
        return v.strip()
