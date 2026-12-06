"""Multimodal Gemini 2.5 Flash Speech-to-Text & Language Detection tool (thinking_budget=0 + retry)."""

from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.services.tracing import is_transient_api_error

NAME = "transcribe_audio_gemini"
DESCRIPTION = (
    "Transcribe an extracted WAV `clip_id` with timestamps and detect spoken language (English, "
    "Hindi, Hinglish, or other) using Gemini 2.5 Flash native audio understanding (replaces GPU Whisper). "
    "Supports `fast_language_probe=true` (15s slice) for ultra-low-cost screening."
)


class Input(StrictModel):
    clip_id: str = Field(
        min_length=4,
        description="Opaque `clip_id` returned by `extract_audio_clip`.",
    )
    fast_language_probe: bool = Field(
        default=False,
        description="If true, sends only the first FAST_LANGUAGE_PROBE_SECONDS (~15s) to rapidly check spoken language at minimal token cost.",
    )


class _SegmentOut(StrictModel):
    start: str = Field(description="Start timestamp formatted as MM:SS.")
    end: str = Field(description="End timestamp formatted as MM:SS.")
    text: str = Field(description="Verbatim spoken words in the original spoken language (keep Hindi in Devanagari or Romanized verbatim; do NOT translate).")


class _STTResponse(StrictModel):
    detected_language: str = Field(description="Primary spoken language name (e.g., 'English', 'Hindi', 'Hindi-English Code-Switched (Hinglish)', 'Spanish').")
    language_code: str = Field(description="ISO 639-1 code (e.g., 'en', 'hi', 'hi-en', 'es', 'fr').")
    language_family: Literal["english", "hindi", "hinglish", "other", "unknown"] = Field(description="Normalized language family.")
    is_english: bool = Field(description="True if the speaker predominantly speaks English.")
    is_hindi: bool = Field(description="True if the speaker predominantly speaks Hindi or Hinglish.")
    english_speech_ratio: float = Field(ge=0.0, le=1.0, description="Estimated fraction of spoken words in English (0.0 to 1.0).")
    audio_quality: str = Field(description="Short assessment of recording clarity, background noise, or music overlap.")
    transcript: str = Field(description="Full verbatim transcript of the provided audio clip without translation.")
    segments: list[_SegmentOut] = Field(default_factory=list, description="Timestamped speech segments.")


def _slice_wav_bytes(wav_path: Path, max_seconds: float) -> tuple[bytes, float]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        total_sec = n_frames / float(sr or 1)
        if total_sec <= max_seconds + 0.25:
            return wav_path.read_bytes(), round(total_sec, 2)
        keep_frames = int(max_seconds * sr)
        raw = wf.readframes(keep_frames)
        params = wf.getparams()

    tmp_path = wav_path.with_name(wav_path.stem + "_probe.wav")
    with wave.open(str(tmp_path), "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        out.writeframes(raw)
    data = tmp_path.read_bytes()
    tmp_path.unlink(missing_ok=True)
    return data, round(keep_frames / float(sr or 1), 2)


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    clip = runtime.get_clip(arguments.clip_id)
    cache_key = f"{arguments.clip_id}:probe={arguments.fast_language_probe}"
    cached = runtime.get_cached_stt(cache_key)
    if cached is not None:
        return {**cached, "cache_hit": True}

    if not runtime.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured; cannot run Gemini audio transcription.")

    wav_path = Path(clip["wav_path"])
    if arguments.fast_language_probe:
        audio_bytes, billed_sec = _slice_wav_bytes(wav_path, runtime.fast_language_probe_seconds)
    else:
        audio_bytes = wav_path.read_bytes()
        billed_sec = float(clip["duration_seconds"])

    if runtime.budget is not None:
        runtime.budget.check_audio_call_allowed(billed_sec)

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=runtime.gemini_api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )
    prompt = (
        "Listen carefully to this audio clip.\n"
        "1) Detect the primary spoken language accurately (English, Hindi, Hinglish/code-switched, or another language).\n"
        "2) Provide a verbatim transcript WITHOUT translating Hindi or any other language into English.\n"
        "3) Provide concise MM:SS timestamped segments covering the spoken audio.\n"
        "4) Note audio quality (clean speech, background music, multiple speakers, noise)."
    )

    config_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": _STTResponse,
    }
    if hasattr(types, "ThinkingConfig"):
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    response = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=runtime.primary_model,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(**config_kwargs),
            )
            break
        except Exception as exc:
            if attempt < 3 and is_transient_api_error(exc):
                time.sleep(1.5 * attempt)
                continue
            raise

    parsed = _STTResponse.model_validate(json.loads(response.text))
    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    out_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
    if runtime.budget is not None:
        runtime.budget.record_audio_call(
            label="tool.transcribe_audio_gemini",
            audio_seconds=billed_sec,
            input_tokens=in_tokens,
            output_tokens=out_tokens or 0,
        )

    is_supported = (
        parsed.is_english
        if runtime.analysis_mode == "english_only"
        else (parsed.is_english or parsed.is_hindi)
    )

    result = {
        "clip_id": arguments.clip_id,
        "fast_language_probe": arguments.fast_language_probe,
        "billed_audio_seconds": billed_sec,
        "cache_hit": False,
        "analysis_mode": runtime.analysis_mode,
        "is_supported_language": is_supported,
        **parsed.model_dump(mode="json"),
        "security_checks": [
            {
                "control": "Bounded Gemini audio STT",
                "outcome": "Passed",
                "evidence": f"Sent {billed_sec}s clipped WAV inline to {runtime.primary_model} (no local Whisper/GPU required).",
            }
        ],
    }
    runtime.set_cached_stt(cache_key, result)
    return result
