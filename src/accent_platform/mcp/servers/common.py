"""Shared bootstrap factory for standalone FastMCP HTTP adapters."""

from __future__ import annotations

from accent_platform.config import settings
from accent_platform.mcp.server import ToolContext, ToolServer
from accent_platform.memory.store import Store
from accent_platform.services.budget import RunBudget
from accent_platform.tools.runtime import MediaRuntime


def default_server(user_id: int | None = None) -> ToolServer:
    cfg = settings()
    store = Store(cfg.resolve_path(cfg.control_db))
    budget = RunBudget(
        max_audio_calls=cfg.max_audio_llm_calls_per_run,
        max_estimated_cost_usd=cfg.max_estimated_cost_usd_per_run,
    )
    runtime = MediaRuntime(
        run_id="mcp_adapter",
        cache_dir=cfg.resolve_path(cfg.media_cache_dir),
        samples_dir=cfg.resolve_path(cfg.samples_dir),
        gemini_api_key=cfg.gemini_api_key.get_secret_value(),
        primary_model=cfg.primary_model,
        analysis_mode=cfg.default_analysis_mode,
        max_audio_sample_seconds=cfg.max_audio_sample_seconds,
        fast_language_probe_seconds=cfg.fast_language_probe_seconds,
        max_download_mb=cfg.max_download_mb,
        media_timeout_seconds=cfg.media_timeout_seconds,
        budget=budget,
    )
    return ToolServer(ToolContext(runtime=runtime, store=store, user_id=user_id))
