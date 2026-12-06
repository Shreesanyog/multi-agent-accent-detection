"""Agent 2: Speech-to-Text & Language Detection Specialist Agent."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "transcription"
    mission = (
        "Produce a clean verbatim timestamped transcript and accurately detect the spoken language "
        "(English, Hindi, Hinglish, or other) while minimizing Gemini 2.5 Flash audio quota usage."
    )
    allowed_tools = [
        "fetch_youtube_captions",
        "transcribe_audio_gemini",
        "detect_text_language",
    ]

    def extra_instructions(self) -> str:
        return (
            "1. Check `prior_results` from `media_intake` first! If `media_intake` already returned non-empty "
            "YouTube captions, validate the language deterministically with `detect_text_language` ($0 cost) "
            "instead of spending Gemini audio quota unnecessarily.\n"
            "2. If `source_type == 'youtube'` and captions were NOT fetched yet, try `fetch_youtube_captions` first ($0 cost).\n"
            "3. If captions are unavailable (Loom, direct MP4/WAV, local sample, or YouTube without subtitles), "
            "call `transcribe_audio_gemini` using the `clip_id` from `media_intake` (keep Hindi verbatim, never translate).\n"
            "4. Always verify the transcript language with `detect_text_language` and include `transcript`, "
            "`segments`, `detected_language`, `language_code`, `language_family`, `is_english`, `is_hindi`, "
            "`is_supported_language`, `english_speech_ratio`, and `transcription_source` in `final_output`."
        )
