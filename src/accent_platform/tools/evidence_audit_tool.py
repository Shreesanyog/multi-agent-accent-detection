"""Deterministic English + Hindi accent evidence auditor & confidence calibration validator."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "audit_accent_evidence"
DESCRIPTION = (
    "Deterministically audit an accent classification against active language-scope gates "
    "(English+Hindi or Strict English-Only), mandatory acoustic listening verification, "
    "cross-language consistency, acoustic DSP quality, phonetic-vs-linguistic consistency, "
    "confidence calibration ceilings, and cost budget rules."
)


class Input(StrictModel):
    detected_language: str = Field(description="Primary detected language from Transcription agent.")
    language_family: str = Field(
        default="english",
        description="Normalized language family from Transcription: 'english', 'hindi', 'hinglish', 'other', or 'unknown'.",
    )
    is_english: bool = Field(default=False, description="True if predominant English speech was detected.")
    is_hindi: bool = Field(default=False, description="True if predominant Hindi or Hinglish speech was detected.")
    predicted_accent: str = Field(description="Primary accent predicted by Accent Classification agent.")
    raw_confidence: float = Field(ge=0.0, le=1.0, description="Initial confidence score (0.0 to 1.0) from Accent Classification agent.")
    acoustic_accent: str = Field(default="", description="Accent supported by acoustic/phonetic analysis.")
    linguistic_accent: str = Field(default="", description="Accent supported by lexical/linguistic analysis (or 'Neutral/Standard').")
    audio_duration_seconds: float = Field(default=0.0, ge=0.0, description="Duration of analyzed audio clip in seconds.")
    snr_proxy_db: float | None = Field(default=None, description="Optional SNR proxy in dB from extract_acoustic_features.")
    speech_activity_ratio: float | None = Field(default=None, description="Optional speech activity ratio (0-1) from extract_acoustic_features.")


def _norm(label: str) -> str:
    return label.strip().lower()


def _label_looks_hindi(label: str) -> bool:
    low = _norm(label)
    return any(k in low for k in ("hindi", "khari boli", "bihari", "bhojpuri", "awadhi", "haryanvi", "punjabi", "bambaiya", "mumbai", "marwari", "rajasthani", "deccani", "hyderabadi"))


def _label_looks_english(label: str) -> bool:
    low = _norm(label)
    return any(k in low for k in ("english", "american", "british", "australian", "canadian", "scottish", "irish", "rp"))


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    analysis_mode = getattr(runtime, "analysis_mode", "english_and_hindi") if runtime else "english_and_hindi"
    conflicts: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, str]] = []
    ceiling = 0.95

    lf = _norm(arguments.language_family)
    if lf not in ("english", "hindi", "hinglish", "other", "unknown"):
        lf = "english" if arguments.is_english else ("hindi" if arguments.is_hindi else "other")

    is_supported = (lf == "english") if analysis_mode == "english_only" else (lf in ("english", "hindi", "hinglish"))
    declined_label = any(tok in _norm(arguments.predicted_accent) for tok in ("non-english", "unsupported", "not applicable", "inconclusive"))

    if not is_supported:
        if not declined_label:
            conflicts.append(
                f"Unsupported-language gate violation (mode={analysis_mode}): detected '{arguments.detected_language}' "
                f"(family={lf}), yet classifier predicted '{arguments.predicted_accent}'."
            )
            checks.append({"control": "Language scope gate", "outcome": "Failed", "evidence": f"Blocked accent claim for unsupported language '{arguments.detected_language}' under {analysis_mode}."})
        else:
            checks.append({"control": "Language scope gate", "outcome": "Passed", "evidence": f"Correctly declined accent classification for '{arguments.detected_language}' under {analysis_mode}."})
        ceiling = min(ceiling, 0.25 if not declined_label else 0.95)
    else:
        checks.append({"control": "Language scope gate", "outcome": "Passed", "evidence": f"Confirmed supported language '{arguments.detected_language}' ({lf}) under {analysis_mode}."})
        if lf == "hindi" and _label_looks_english(arguments.predicted_accent) and not _label_looks_hindi(arguments.predicted_accent):
            conflicts.append(
                f"Cross-language label mismatch: spoken audio is Hindi, yet predicted accent '{arguments.predicted_accent}' is an English accent category."
            )
            checks.append({"control": "Cross-language consistency", "outcome": "Failed", "evidence": "Blocked English accent label on Hindi speech."})
            ceiling = min(ceiling, 0.30)
        elif lf == "english" and _label_looks_hindi(arguments.predicted_accent) and not _label_looks_english(arguments.predicted_accent):
            conflicts.append(
                f"Cross-language label mismatch: spoken audio is English, yet predicted accent '{arguments.predicted_accent}' is a Hindi regional category."
            )
            checks.append({"control": "Cross-language consistency", "outcome": "Failed", "evidence": "Blocked Hindi accent label on English speech."})
            ceiling = min(ceiling, 0.30)
        else:
            checks.append({"control": "Cross-language consistency", "outcome": "Passed", "evidence": f"Predicted accent matches '{lf}' language family."})

    has_clips = bool(runtime and runtime.list_clips())
    phonetics_ran = bool(runtime and getattr(runtime, "_phonetics_cache", {}))
    budget_snapshot = runtime.budget.snapshot() if (runtime and runtime.budget) else {}
    audio_calls_made = int(budget_snapshot.get("audio_llm_calls", 0))

    if is_supported and not declined_label:
        if has_clips and not phonetics_ran and audio_calls_made == 0:
            conflicts.append(
                "Acoustic listening skipped: `analyze_audio_phonetics_gemini` was NOT called (0 audio LLM calls); "
                "accent prediction was guessed from text/DSP alone without hearing the voice."
            )
            ceiling = min(ceiling, 0.35)
            checks.append({
                "control": "Acoustic phonetic listening",
                "outcome": "Failed",
                "evidence": "0 multimodal audio calls executed despite extracted WAV clip; confidence capped at 0.35.",
            })
        elif phonetics_ran or audio_calls_made >= 1:
            checks.append({
                "control": "Acoustic phonetic listening",
                "outcome": "Passed",
                "evidence": f"Verified {audio_calls_made} Gemini native audio call(s) analyzed the extracted WAV clip.",
            })

    if arguments.audio_duration_seconds <= 0:
        warnings.append("No acoustic audio clip duration recorded; prediction relies solely on text/captions.")
        ceiling = min(ceiling, 0.55)
        checks.append({"control": "Acoustic evidence presence", "outcome": "Attention", "evidence": "0s audio clip; confidence capped at 0.55."})
    elif arguments.audio_duration_seconds < 12.0:
        warnings.append(f"Short audio clip ({arguments.audio_duration_seconds:.1f}s < 12s); accent cues may be sparse.")
        ceiling = min(ceiling, 0.72)
        checks.append({"control": "Audio sample sufficiency", "outcome": "Attention", "evidence": f"Short clip ({arguments.audio_duration_seconds:.1f}s); confidence capped at 0.72."})
    else:
        checks.append({"control": "Audio sample sufficiency", "outcome": "Passed", "evidence": f"Analyzed {arguments.audio_duration_seconds:.1f}s speech window."})

    if arguments.snr_proxy_db is not None and arguments.snr_proxy_db < 10.0:
        warnings.append(f"Low signal-to-noise proxy ({arguments.snr_proxy_db} dB); background noise may distort phonetic cues.")
        ceiling = min(ceiling, 0.75)
    if arguments.speech_activity_ratio is not None and arguments.speech_activity_ratio < 0.30:
        warnings.append(f"Low active speech ratio ({arguments.speech_activity_ratio:.2f}); mostly silence or music.")
        ceiling = min(ceiling, 0.70)

    ac = _norm(arguments.acoustic_accent)
    lg = _norm(arguments.linguistic_accent)
    neutral_ling = not lg or any(k in lg for k in ("neutral", "international", "standard", "none", "inconclusive", "n/a"))
    if ac and not neutral_ling:
        stop = {"english", "hindi", "accent", "influenced"}
        ac_tokens = set(ac.replace("(", " ").replace(")", " ").replace("/", " ").replace("-", " ").split()) - stop
        lg_tokens = set(lg.replace("(", " ").replace(")", " ").replace("/", " ").replace("-", " ").split()) - stop
        if not (ac_tokens & lg_tokens):
            conflicts.append(
                f"Modality conflict: acoustic evidence points to '{arguments.acoustic_accent}' whereas linguistic markers point to '{arguments.linguistic_accent}'."
            )
            ceiling = min(ceiling, 0.78)
            checks.append({"control": "Acoustic-Linguistic consistency", "outcome": "Attention", "evidence": "Divergent acoustic vs. lexical signals flagged for Critic review."})
        else:
            checks.append({"control": "Acoustic-Linguistic consistency", "outcome": "Passed", "evidence": "Acoustic and linguistic indicators align."})
    else:
        checks.append({"control": "Acoustic-Linguistic consistency", "outcome": "Passed", "evidence": "Lexicon is standard/neutral; classification grounded primarily in acoustics."})

    if budget_snapshot:
        checks.append(
            {
                "control": "Gemini audio & cost guardrail",
                "outcome": "Passed" if budget_snapshot.get("within_budget", True) else "Attention",
                "evidence": (
                    f"{budget_snapshot.get('audio_llm_calls', 0)}/{budget_snapshot.get('max_audio_calls', 2)} audio calls; "
                    f"est. ${budget_snapshot.get('estimated_cost_usd', 0.0):.5f}."
                ),
            }
        )

    calibrated = round(min(float(arguments.raw_confidence), ceiling), 2)
    has_hard_fail = any(c["outcome"] == "Failed" for c in checks)
    approved = not has_hard_fail and (len(conflicts) == 0 or (is_supported and calibrated <= ceiling))

    return {
        "approved": approved,
        "analysis_mode": analysis_mode,
        "is_supported_language": is_supported,
        "phonetics_listened": phonetics_ran or audio_calls_made >= 1,
        "raw_confidence": round(float(arguments.raw_confidence), 2),
        "recommended_calibrated_confidence": calibrated,
        "confidence_ceiling": ceiling,
        "conflicts": conflicts,
        "warnings": warnings,
        "security_checks": checks,
    }
