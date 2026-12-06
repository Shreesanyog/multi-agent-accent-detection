"""Dynamic specialist agent directory and factory."""

from __future__ import annotations

from importlib import import_module
from typing import Any

DESCRIPTIONS: dict[str, str] = {
    "media_intake": "Validate video/audio URLs (YouTube, Loom, direct MP4/WAV, or registered sample), inspect metadata via stdlib urllib/yt-dlp (no httpx), and extract a bounded 16 kHz mono WAV speech clip without system FFmpeg.",
    "transcription": "Obtain timestamped transcript and detect spoken language (English, Hindi, Hinglish, or other) by choosing zero-cost YouTube captions first or bounded Gemini 2.5 Flash audio STT.",
    "linguistic": "Analyze English or Hindi/Hinglish transcript vocabulary, grammar, regional idioms, spelling, and discourse markers against the governed English+Hindi accent rubric.",
    "accent_classifier": "Combine CPU acoustic DSP metrics, bounded Gemini 2.5 Flash phonetic audio listening, and transcript cues to predict the most likely English or Hindi regional accent with initial confidence.",
    "critic": "Audit classification results against language-scope gates, cross-language consistency, and acoustic-vs-linguistic agreement; identify conflicting evidence, suggest alternative hypotheses, and calibrate confidence.",
    "reporting": "Consolidate verified evidence from all completed agents into a clear, explainable accent analysis summary and optional user memory update.",
    "memory": "Search or persist durable non-sensitive user preferences and prior accent analysis notes.",
    "observability": "Inspect OpenTelemetry execution traces and Gemini 2.5 Flash audio/token budget telemetry.",
}


def descriptions() -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in DESCRIPTIONS.items())


def build(model: Any, clients: Any, max_calls: int = 6) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    for name in DESCRIPTIONS:
        module = import_module(f"accent_platform.agents.{name}")
        agents[name] = module.Agent(model=model, clients=clients, max_calls=max_calls)
    return agents
