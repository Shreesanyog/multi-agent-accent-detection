"""Multimodal Gemini 2.5 Flash Acoustic/Phonetic Accent Listener Tool (bounded thinking + retry)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.services.tracing import is_transient_api_error

NAME = "analyze_audio_phonetics_gemini"
DESCRIPTION = (
    "MANDATORY acoustic listening tool: uses Gemini 2.5 Flash native audio on an extracted WAV `clip_id` "
    "to identify phonetic/acoustic accent cues for English accents (Australian, British, US, Indian, Canadian, "
    "Scottish/Irish, European L2) OR Hindi regional accents (Delhi/Khari Boli, Bihari/Eastern UP, Haryanvi, "
    "Punjabi, Mumbai/Bambaiya, Rajasthani, Deccani). Cached per clip and budget-guarded."
)


class Input(StrictModel):
    clip_id: str = Field(
        min_length=4,
        description="Opaque `clip_id` returned by `extract_audio_clip`.",
    )
    transcript_hint: str = Field(
        default="",
        description="Optional short transcript excerpt (<=800 chars) to anchor phonetic observations to spoken words.",
    )


class _PhoneticCue(StrictModel):
    feature: str = Field(description="Phonetic feature name (e.g., 'Non-rhoticity', 'Australian MOUTH/FACE diphthong shift', 'Alveolar flapping', 'Retroflex consonants', 'Punjabi tonal contour', 'Prosody/rhythm').")
    observation: str = Field(description="Specific audible pronunciation heard in the clip citing exact spoken word(s).")
    timestamp: str = Field(default="N/A", description="Approximate MM:SS timestamp where this cue was heard.")
    indicates_accent: str = Field(description="Accent category supported by this acoustic cue.")


class _Candidate(StrictModel):
    accent: str = Field(description="English or Hindi accent category name.")
    confidence: float = Field(ge=0.0, le=1.0, description="Acoustic confidence score between 0.0 and 1.0.")
    rationale: str = Field(description="Brief acoustic justification.")


class _PhoneticAnalysisOut(StrictModel):
    detected_language: str = Field(description="Spoken language heard in the audio clip.")
    language_family: Literal["english", "hindi", "hinglish", "other", "unknown"] = Field(description="Normalized spoken language family.")
    is_english_audio: bool = Field(description="True if predominantly English.")
    is_hindi_audio: bool = Field(description="True if predominantly Hindi or Hinglish.")
    primary_acoustic_accent: str = Field(description="Top accent based strictly on audio phonology within the detected language, or 'Not Applicable (Unsupported Language)' / 'Inconclusive'.")
    acoustic_confidence: float = Field(ge=0.0, le=1.0, description="Calibrated acoustic-only confidence between 0.0 and 1.0.")
    rhoticity_or_articulation: str = Field(description="Key articulatory profile (e.g., 'Non-rhotic', 'Rhotic', 'Heavy retroflexion', 'Punjabi tonal aspirates').")
    speech_rhythm: str = Field(description="Observed prosodic rhythm: 'Stress-timed', 'Syllable-timed', 'Mixed', or 'N/A'.")
    phonetic_cues: list[_PhoneticCue] = Field(default_factory=list, description="Concrete audible phonetic cues heard in the recording.")
    alternative_candidates: list[_Candidate] = Field(default_factory=list, description="Runner-up acoustic accent hypotheses within the SAME language family.")
    acoustic_limitations: list[str] = Field(default_factory=list, description="Audio artifacts, background music, multiple speakers, or short-clip caveats.")


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    clip = runtime.get_clip(arguments.clip_id)

    cached = runtime.get_cached_phonetics(arguments.clip_id)
    if cached is not None:
        return {**cached, "cache_hit": True}

    if not runtime.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured; cannot run Gemini phonetic audio analysis.")

    wav_path = Path(clip["wav_path"])
    billed_sec = float(clip["duration_seconds"])
    if runtime.budget is not None:
        runtime.budget.check_audio_call_allowed(billed_sec)

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=runtime.gemini_api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )
    hint = arguments.transcript_hint.strip()[:800]

    if runtime.analysis_mode == "english_only":
        mode_rule = (
            "1. Active mode is STRICT ENGLISH-ONLY. First verify if the speaker is speaking English. "
            "If the audio is Hindi or any non-English language, set is_english_audio=false, "
            "primary_acoustic_accent='Not Applicable (Non-English)', and do NOT invent an English accent.\n"
        )
    else:
        mode_rule = (
            "1. Active mode is ENGLISH + HINDI ACCENT DETECTION.\n"
            "   - If the audio is English, classify carefully among: General American (US), British English (RP / Southern England), "
            "Australian English, Indian English, Canadian English, Scottish / Irish English, or Continental European English (L2).\n"
            "   - If the audio is Hindi or Hinglish, classify among: Standard / Delhi Hindi (Khari Boli), "
            "Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced), Haryanvi-Influenced Hindi, Punjabi-Influenced Hindi, "
            "Mumbai / Marathi-Influenced Hindi (Bambaiya), Rajasthani / Marwari-Influenced Hindi, or South Indian / Deccani-Influenced Hindi. "
            "NEVER label a Hindi recording as an English accent!\n"
            "   - If another unsupported language (Spanish, French, etc.), set primary_acoustic_accent='Not Applicable (Unsupported Language)'.\n"
        )

    prompt = (
        "You are a forensic phonetician listening directly to raw WAV audio to classify the speaker's accent.\n"
        "CRITICAL: Do NOT assume General American just because the transcript words look neutral! Listen closely to the ACTUAL VOICE.\n"
        "Rules:\n"
        f"{mode_rule}"
        "2. Perform a disciplined phonetic check on the audio:\n"
        "   - Rhoticity test (English): Are post-vocalic /r/ sounds pronounced (rhotic: US, Canadian, Irish, Scottish) "
        "or dropped before consonants/word-ends (non-rhotic: Australian, British RP/Southern England, New Zealand — e.g., 'power' -> 'pow-uh', 'turns' -> 'tuhns', 'more' -> 'maw')?\n"
        "   - Australian vs British vs US vowel test: Listen for Australian shifted diphthongs — fronted/raised MOUTH ('out', 'how', 'power'), "
        "wide FACE ('mate', 'day'), backed PRICE ('violence', 'like'), raised TRAP, fronted KIT, plus flapped /t/ in non-rhotic speech "
        "(Australian combines non-rhotic /r/ with shifted vowels and occasional flapped /t/, whereas British RP keeps crisp aspirated /t/ and unshifted vowels).\n"
        "   - Indian English test: Retroflex /t, d/, dental stops for 'th', unaspirated p/t/k, v/w merger, syllable-timed cadence.\n"
        "   - Hindi regional test: Khari Boli crisp dental/retroflex, Bihari/Purvanchali rising-falling cadence & s/sh merger, "
        "Haryanvi strong retroflexion & clipped vowels, Punjabi tonal contour on gh/jh/dh/bh, Mumbai/Marathi rhythm, Rajasthani nasalization, Deccani cadence.\n"
        "3. Cite specific spoken words from the clip and approximate MM:SS timestamps for every cue.\n"
        "4. Be calibrated: never output >0.92 confidence on short (<60s) or noisy recordings.\n"
        f"Optional transcript reference: {hint or 'None provided'}"
    )

    config_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": _PhoneticAnalysisOut,
    }
    if hasattr(types, "ThinkingConfig"):
        t_budget = int(getattr(runtime, "phonetics_thinking_budget", 512))
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=t_budget)

    response = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=runtime.primary_model,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=wav_path.read_bytes(), mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(**config_kwargs),
            )
            break
        except Exception as exc:
            if attempt < 3 and is_transient_api_error(exc):
                time.sleep(1.5 * attempt)
                continue
            raise

    parsed = _PhoneticAnalysisOut.model_validate(json.loads(response.text))
    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    out_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
    if runtime.budget is not None:
        runtime.budget.record_audio_call(
            label="tool.analyze_audio_phonetics_gemini",
            audio_seconds=billed_sec,
            input_tokens=in_tokens,
            output_tokens=out_tokens or 0,
        )

    result = {
        "clip_id": arguments.clip_id,
        "billed_audio_seconds": billed_sec,
        "phonetics_verified": True,
        "cache_hit": False,
        "analysis_mode": runtime.analysis_mode,
        **parsed.model_dump(mode="json"),
        "security_checks": [
            {
                "control": "Bounded Gemini phonetic audio call",
                "outcome": "Passed",
                "evidence": f"Listened to {billed_sec}s WAV via {runtime.primary_model} ({runtime.analysis_mode}): heard '{parsed.primary_acoustic_accent}'.",
            }
        ],
    }
    runtime.set_cached_phonetics(arguments.clip_id, result)
    return result
