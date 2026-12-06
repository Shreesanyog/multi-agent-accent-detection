"""Zero-cost, sub-second YouTube captions & language metadata fetcher (English + Hindi aware)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.security.url_guard import extract_youtube_video_id, validate_media_source

NAME = "fetch_youtube_captions"
DESCRIPTION = (
    "Fetch free timestamped YouTube subtitles/auto-captions (English, Hindi, or other) and detect "
    "the spoken caption language with zero LLM cost. Use FIRST for YouTube URLs before Gemini STT."
)


class Input(StrictModel):
    url: str = Field(
        min_length=5,
        description="Public YouTube video URL (youtube.com/watch, youtu.be, or youtube.com/shorts).",
    )
    max_seconds: float = Field(
        default=120.0,
        ge=15.0,
        le=600.0,
        description="Maximum caption time horizon in seconds to keep agent prompts compact.",
    )


def _format_ts(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    samples_dir = runtime.samples_dir if runtime is not None else None
    analysis_mode = getattr(runtime, "analysis_mode", "english_and_hindi")
    validated = validate_media_source(arguments.url, samples_dir=samples_dir, resolve_dns=False)
    video_id = extract_youtube_video_id(validated["normalized_url"])
    if not video_id:
        return {"available": False, "reason": "URL is not a recognized YouTube video URL.", "segments": [], "transcript": ""}

    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore
    except ImportError:
        return {"available": False, "reason": "youtube-transcript-api package is not installed.", "segments": [], "transcript": ""}

    try:
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        else:
            transcript_list = YouTubeTranscriptApi().list(video_id)

        available_tracks = []
        chosen = None
        for track in transcript_list:
            lang_code = str(getattr(track, "language_code", "unknown"))
            lang_name = str(getattr(track, "language", lang_code))
            is_gen = bool(getattr(track, "is_generated", False))
            available_tracks.append({"language_code": lang_code, "language": lang_name, "is_generated": is_gen})
            if chosen is None:
                chosen = track
            elif getattr(chosen, "is_generated", True) and not is_gen:
                chosen = track

        if chosen is None:
            return {"available": False, "video_id": video_id, "reason": "No caption tracks found.", "segments": [], "transcript": ""}

        raw_snippets = chosen.fetch()
        segments = []
        texts = []
        for item in raw_snippets:
            start = float(item["start"] if isinstance(item, dict) else getattr(item, "start", 0.0))
            dur = float(item["duration"] if isinstance(item, dict) else getattr(item, "duration", 0.0))
            text = str(item["text"] if isinstance(item, dict) else getattr(item, "text", "")).replace("\n", " ").strip()
            if start > arguments.max_seconds:
                break
            if text:
                segments.append({"start": _format_ts(start), "end": _format_ts(start + dur), "text": text})
                texts.append(text)

        lang_code = str(getattr(chosen, "language_code", "unknown")).lower()
        lang_name = str(getattr(chosen, "language", lang_code))
        is_english = lang_code.startswith("en")
        is_hindi = lang_code.startswith("hi")
        language_family = "english" if is_english else ("hindi" if is_hindi else "other")
        is_supported = is_english if analysis_mode == "english_only" else (is_english or is_hindi)

        return {
            "available": True,
            "video_id": video_id,
            "language_code": lang_code,
            "language_name": lang_name,
            "language_family": language_family,
            "is_generated_caption": bool(getattr(chosen, "is_generated", False)),
            "is_english": is_english,
            "is_hindi": is_hindi,
            "is_supported_language": is_supported,
            "analysis_mode": analysis_mode,
            "available_tracks": available_tracks,
            "segment_count": len(segments),
            "segments": segments[:60],
            "transcript": " ".join(texts),
            "llm_tokens_used": 0,
        }
    except Exception as exc:
        return {
            "available": False,
            "video_id": video_id,
            "reason": f"Captions unavailable: {type(exc).__name__}: {exc}",
            "segments": [],
            "transcript": "",
        }
