"""Environment-backed settings for mock and live generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

from resume_tailor.models import LlmMode, MockScenario

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Settings:
    llm_mode: LlmMode
    mock_scenario: MockScenario
    openai_api_key: str | None
    openai_model: str
    openai_base_url: str
    openai_timeout_seconds: int
    openai_json_mode: bool


def load_settings(env_file: str | None = ".env") -> Settings:
    if env_file:
        load_dotenv(env_file, override=False)

    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode not in {"mock", "live"}:
        raise ValueError("LLM_MODE must be 'mock' or 'live'")

    scenario = os.getenv("MOCK_SCENARIO", "success").strip().lower()
    if scenario not in {"success", "missing_required_experience"}:
        raise ValueError(
            "MOCK_SCENARIO must be 'success' or 'missing_required_experience'"
        )

    timeout_raw = os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
    json_mode_raw = os.getenv("OPENAI_JSON_MODE", "true").strip().lower()

    return Settings(
        llm_mode=mode,  # type: ignore[arg-type]
        mock_scenario=scenario,  # type: ignore[arg-type]
        openai_api_key=_empty_to_none(os.getenv("OPENAI_API_KEY")),
        openai_model=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
        or DEFAULT_OPENAI_MODEL,
        openai_base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).rstrip("/"),
        openai_timeout_seconds=int(timeout_raw),
        openai_json_mode=json_mode_raw not in {"0", "false", "no"},
    )


def _empty_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
