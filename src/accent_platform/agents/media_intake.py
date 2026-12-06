"""Agent 1: Media Intake / Video Processing Specialist Agent."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "media_intake"
    mission = (
        "Validate the submitted public video/audio URL (YouTube, Loom, direct MP4/MP3/WAV) "
        "or registered `sample://` reference, inspect metadata, and extract a bounded 16 kHz mono "
        "WAV speech clip without system FFmpeg or httpx."
    )
    allowed_tools = [
        "validate_media_url",
        "probe_media_metadata",
        "extract_audio_clip",
        "fetch_youtube_captions",
    ]

    def extra_instructions(self) -> str:
        return (
            "1. Always start by calling `validate_media_url` to verify SSRF safety and detect source_type.\n"
            "2. For YouTube URLs, call `fetch_youtube_captions` early ($0 cost) or `probe_media_metadata` "
            "to inspect duration and check `is_supported_language` under the active analysis_mode.\n"
            "3. Remember: in `english_and_hindi` mode, BOTH English AND Hindi/Hinglish videos are supported! "
            "So ALWAYS call `extract_audio_clip` (<=45s, skip_leading_silence=true) for English, Hindi, Hinglish, "
            "or unknown-language videos so downstream acoustic DSP and phonetic listening have a real WAV `clip_id`.\n"
            "4. Only skip full 45s extraction if captions already prove `is_supported_language == false` (e.g., Spanish/French, "
            "or Hindi when active mode is `english_only`).\n"
            "5. Always include `normalized_url`, `source_type`, `clip_id`, `duration_seconds`, and any `youtube_captions` "
            "or `metadata` in your `final_output`."
        )
