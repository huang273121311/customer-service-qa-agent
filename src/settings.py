"""Load model connection settings and multi-model profiles from the local environment."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr


class ModelSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    profile: str = "default"
    base_url: HttpUrl
    model_name: str = Field(min_length=1)
    api_key: SecretStr = Field(min_length=1)
    max_concurrency: int = Field(default=5, ge=1, le=50)
    timeout_seconds: float = Field(default=45.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)


def _read_env_map(env_path: Path | None = None) -> dict[str, str | None]:
    path = env_path or (Path(__file__).resolve().parents[1] / ".env")
    local_values = dotenv_values(path, interpolate=False) if path.exists() else {}
    merged: dict[str, str | None] = dict(local_values)
    for key, value in os.environ.items():
        merged[key] = value
    return merged


def _get_non_empty(env_map: dict[str, str | None], *keys: str) -> str | None:
    for key in keys:
        val = env_map.get(key)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


def load_model_settings(
    profile: str = "default",
    env_path: Path | None = None,
) -> ModelSettings:
    """Load settings for the default model or a named secondary profile (e.g. 'qwen').

    Environment variables take precedence over the local .env file.
    - profile='default' reads MODEL_BASE_URL, MODEL_NAME, MODEL_API_KEY.
    - profile='qwen' reads QWEN_BASE_URL, QWEN_MODEL_NAME (or QWEN_NAME), QWEN_API_KEY.
    """
    env_map = _read_env_map(env_path)
    normalized = profile.strip().lower() or "default"

    if normalized == "default":
        base_url = _get_non_empty(env_map, "MODEL_BASE_URL")
        model_name = _get_non_empty(env_map, "MODEL_NAME")
        api_key = _get_non_empty(env_map, "MODEL_API_KEY")
    else:
        prefix = normalized.upper()
        base_url = _get_non_empty(env_map, f"{prefix}_BASE_URL")
        model_name = _get_non_empty(env_map, f"{prefix}_MODEL_NAME", f"{prefix}_NAME")
        api_key = _get_non_empty(env_map, f"{prefix}_API_KEY")

    payload: dict[str, object] = {
        "profile": normalized,
        "base_url": base_url,
        "model_name": model_name,
        "api_key": api_key,
    }

    if (v := _get_non_empty(env_map, "LLM_MAX_CONCURRENCY")) is not None:
        payload["max_concurrency"] = v
    if (v := _get_non_empty(env_map, "LLM_TIMEOUT_SECONDS")) is not None:
        payload["timeout_seconds"] = v
    if (v := _get_non_empty(env_map, "LLM_MAX_RETRIES")) is not None:
        payload["max_retries"] = v

    return ModelSettings.model_validate(payload)


def list_configured_profiles(env_path: Path | None = None) -> list[str]:
    """Return profile names that have an API key configured in .env or environment."""
    env_map = _read_env_map(env_path)
    profiles: list[str] = []
    if _get_non_empty(env_map, "MODEL_API_KEY"):
        profiles.append("default")
    for key, val in env_map.items():
        if key.endswith("_API_KEY") and key != "MODEL_API_KEY" and val and val.strip():
            prefix = key[: -len("_API_KEY")].lower()
            if prefix not in profiles:
                profiles.append(prefix)
    return profiles
