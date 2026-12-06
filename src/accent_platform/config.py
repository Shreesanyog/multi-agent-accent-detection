"""Centralized application settings with secret masking and cost/safety guardrails."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings (Gemini 2.5 Flash only)
    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Google Gemini API key stored as SecretStr so it never leaks into logs.",
    )
    primary_model: str = Field(
        default="gemini-2.5-flash",
        description="Single Gemini model used for reasoning, multimodal audio STT, and phonetic analysis.",
    )
    thinking_budget: int = Field(
        default=0,
        ge=0,
        le=8192,
        description="Gemini 2.5 Flash thinking token budget for agent routing/structured JSON (0 disables slow thinking loops to prevent 504 DEADLINE_EXCEEDED and save output cost).",
    )
    phonetics_thinking_budget: int = Field(
        default=512,
        ge=0,
        le=4096,
        description="Small bounded Gemini 2.5 Flash thinking budget used ONLY during acoustic phonetic audio listening for sharper vowel/rhoticity discrimination without timing out.",
    )
    model_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=120,
        description="Per-call network timeout in seconds for Gemini API invocations.",
    )
    default_analysis_mode: Literal["english_and_hindi", "english_only"] = Field(
        default="english_and_hindi",
        description="Default language accent scope: 'english_and_hindi' classifies both English and Hindi regional accents; 'english_only' enforces strict English-only gating.",
    )

    # CPU-only, zero-system-FFmpeg, zero-httpx media & quota guardrails
    max_audio_sample_seconds: int = Field(
        default=45,
        ge=10,
        le=180,
        description="Maximum speech window (seconds) extracted from long videos to keep latency low and Gemini audio token costs minimal (~25-32 tokens/sec).",
    )
    fast_language_probe_seconds: int = Field(
        default=15,
        ge=5,
        le=30,
        description="Short probe clip duration used when quickly checking spoken language on non-captioned audio.",
    )
    max_download_mb: int = Field(
        default=50,
        ge=5,
        le=250,
        description="Hard upper bound in megabytes for downloading remote media streams to prevent memory/bandwidth exhaustion.",
    )
    media_timeout_seconds: int = Field(
        default=25,
        ge=5,
        le=120,
        description="HTTP/media extraction timeout in seconds.",
    )
    max_audio_llm_calls_per_run: int = Field(
        default=2,
        ge=1,
        le=4,
        description="Hard cap on multimodal Gemini audio calls per workflow run (e.g., max 1 STT + 1 phonetic analysis) to protect Tier 1 quota and cost.",
    )
    max_tool_calls_per_agent: int = Field(
        default=6,
        ge=2,
        le=12,
        description="Maximum ReAct tool-selection iterations allowed per specialist agent.",
    )
    max_estimated_cost_usd_per_run: float = Field(
        default=0.05,
        ge=0.005,
        le=1.0,
        description="Hard estimated USD cost guardrail per analysis run.",
    )

    # MCP transport settings
    mcp_mode: Literal["inprocess", "remote"] = Field(
        default="inprocess",
        description="Tool transport mode. Only 'inprocess' is enabled in the workflow until remote Bearer auth is configured.",
    )
    mcp_media_url: str = Field(default="http://127.0.0.1:8201/mcp", description="Standalone Media FastMCP server URL.")
    mcp_speech_url: str = Field(default="http://127.0.0.1:8202/mcp", description="Standalone Speech FastMCP server URL.")
    mcp_analysis_url: str = Field(default="http://127.0.0.1:8203/mcp", description="Standalone Analysis & Audit FastMCP server URL.")
    mcp_memory_url: str = Field(default="http://127.0.0.1:8204/mcp", description="Standalone Memory FastMCP server URL.")
    mcp_observability_url: str = Field(default="http://127.0.0.1:8205/mcp", description="Standalone Observability FastMCP server URL.")

    # Local persistence paths
    control_db: Path = Field(default=ROOT / "data" / "control.db", description="SQLite database for RBAC users, threads, memory, rubric, runs, and OTel traces.")
    checkpoints_db: Path = Field(default=ROOT / "data" / "checkpoints.db", description="SQLite database for LangGraph SqliteSaver execution checkpoints.")
    media_cache_dir: Path = Field(default=ROOT / "data" / "media_cache", description="Temporary workspace for extracted 16kHz mono WAV speech clips.")
    samples_dir: Path = Field(default=ROOT / "data" / "samples", description="Admin-managed local audio samples allowed for offline/demo evaluation.")

    # Bootstrap seed accounts
    seed_admin_user: str = Field(default="admin", description="Initial seeded admin username.")
    seed_admin_pass: SecretStr = Field(default=SecretStr("Admin@12345"), description="Initial seeded admin password.")
    seed_analyst_user: str = Field(default="analyst", description="Initial seeded analyst username.")
    seed_analyst_pass: SecretStr = Field(default=SecretStr("Analyst@12345"), description="Initial seeded analyst password.")

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else (ROOT / path).resolve()


@lru_cache(maxsize=1)
def settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()
