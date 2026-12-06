"""Agent 4: Acoustic & Multimodal Accent Classification Specialist Agent (English + Hindi)."""

from __future__ import annotations

from typing import Any

from accent_platform.agents.base import SpecialistAgent
from accent_platform.contracts import AgentResult, TaskSpec


class Agent(SpecialistAgent):
    name = "accent_classifier"
    mission = (
        "Analyze objective CPU acoustic DSP metrics, LISTEN directly to phonetic realizations in the audio clip "
        "via `analyze_audio_phonetics_gemini`, and combine acoustic + transcript cues to classify the speaker's "
        "English or Hindi regional accent with calibrated confidence."
    )
    allowed_tools = [
        "extract_acoustic_features",
        "analyze_audio_phonetics_gemini",
        "search_accent_lexicon",
    ]

    def extra_instructions(self) -> str:
        return (
            "1. Check `prior_results` (`media_intake` for `clip_id`, `transcription` for `language_family`, `is_supported_language`, and `transcript`).\n"
            "2. If `is_supported_language` is false, do NOT spend Gemini phonetic audio quota! Optionally run `extract_acoustic_features` ($0 CPU DSP) "
            "if `clip_id` exists, and complete with `predicted_accent='Not Applicable (Unsupported Language)'` and `confidence_score=0.0`.\n"
            "3. For supported English, Hindi, or Hinglish speech with a `clip_id`, you MUST execute BOTH acoustic tools before completing:\n"
            "   a) Call `extract_acoustic_features` ($0 CPU DSP) for objective F0 pitch, syllable rate, pause ratio, and SNR.\n"
            "   b) Call `analyze_audio_phonetics_gemini(clip_id=..., transcript_hint=...)` so Gemini ACTUALLY LISTENS to the raw WAV voice "
            "(rhoticity, Australian/British/US/Indian/Canadian vowel shifts, T-flapping, retroflexion, or Hindi regional phonetics). "
            "NEVER guess an accent from DSP numbers or neutral text alone without calling `analyze_audio_phonetics_gemini`!\n"
            "   c) Optionally call `search_accent_lexicon` filtered by `language_family` ('english' or 'hindi') to align labels to the governed rubric.\n"
            "4. Base your `predicted_accent`, `phonetic_cues`, and `alternative_hypotheses` faithfully on what `analyze_audio_phonetics_gemini` actually heard.\n"
            "5. Never output an English accent label for Hindi speech, or a Hindi accent label for English speech.\n"
            "6. In `final_output`, include `clip_id`, `language_family`, `predicted_accent`, `confidence_score`, `phonetics_verified`, "
            "`acoustic_dsp`, `phonetic_cues`, `alternative_hypotheses`, and `clip_duration_seconds`."
        )

    @staticmethod
    def _extract_context_flags(prior_results: list[AgentResult]) -> tuple[str | None, bool]:
        clip_id: str | None = None
        is_supported = True
        for res in prior_results:
            out = res.output if isinstance(res.output, dict) else {}
            if not clip_id and isinstance(out.get("clip_id"), str) and out["clip_id"].startswith("clip_"):
                clip_id = out["clip_id"]
            if res.agent == "transcription" and "is_supported_language" in out:
                is_supported = bool(out["is_supported_language"])
        return clip_id, is_supported

    def validate_completion(
        self,
        task: TaskSpec,
        prior_results: list[AgentResult],
        evidence: list[dict[str, Any]],
        final_output: dict[str, Any],
    ) -> str | None:
        clip_id, is_supported = self._extract_context_flags(prior_results)
        if not is_supported or not clip_id:
            return None

        phonetics_attempted = any(item.get("tool") == "analyze_audio_phonetics_gemini" for item in evidence)
        if not phonetics_attempted:
            return (
                f"Completion rejected: you MUST call `analyze_audio_phonetics_gemini` with `clip_id='{clip_id}'` "
                "before finishing! You cannot classify a spoken accent from pitch/SNR numbers or neutral text without listening to the WAV audio."
            )

        dsp_attempted = any(item.get("tool") == "extract_acoustic_features" for item in evidence)
        if not dsp_attempted:
            return (
                f"Completion rejected: please also call `extract_acoustic_features` with `clip_id='{clip_id}'` "
                "to include objective CPU signal quality metrics (F0 pitch, SNR, speech activity ratio)."
            )
        return None

    def enrich_final_output(
        self,
        evidence: list[dict[str, Any]],
        merged_output: dict[str, Any],
    ) -> dict[str, Any]:
        for item in evidence:
            tool = item.get("tool")
            res = item.get("result")
            if not isinstance(res, dict):
                continue
            if tool == "extract_acoustic_features":
                merged_output.setdefault("acoustic_dsp", res)
                merged_output.setdefault("clip_duration_seconds", res.get("duration_seconds"))
            elif tool == "analyze_audio_phonetics_gemini":
                merged_output["phonetics_verified"] = True
                merged_output["acoustic_primary_accent"] = res.get("primary_acoustic_accent")
                if res.get("phonetic_cues"):
                    merged_output["phonetic_cues"] = res["phonetic_cues"]
                if res.get("alternative_candidates") and not merged_output.get("alternative_hypotheses"):
                    merged_output["alternative_hypotheses"] = res["alternative_candidates"]
        merged_output.setdefault("phonetics_verified", False)
        return merged_output
