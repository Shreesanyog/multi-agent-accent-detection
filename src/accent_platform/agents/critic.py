"""Agent 5: Critic & Validation Specialist Agent (English + Hindi)."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "critic"
    mission = (
        "Critically review upstream transcription, linguistic, and accent classification evidence; "
        "audit language-scope gates, cross-language consistency, and acoustic-vs-linguistic conflicts; "
        "propose alternative accent hypotheses; and calibrate final confidence."
    )
    allowed_tools = [
        "audit_accent_evidence",
        "search_accent_lexicon",
        "get_traces",
    ]

    def extra_instructions(self) -> str:
        return (
            "1. Always call `audit_accent_evidence` first using the exact metrics from `transcription`, `linguistic`, "
            "and `accent_classifier` in `prior_results` (`detected_language`, `language_family`, `is_english`, `is_hindi`, "
            "`predicted_accent`, `raw_confidence`, `acoustic_accent`, `linguistic_accent`, `audio_duration_seconds`, "
            "`snr_proxy_db`, `speech_activity_ratio`).\n"
            "2. Inspect the audit's `approved`, `conflicts`, `warnings`, and `recommended_calibrated_confidence`.\n"
            "3. Call `search_accent_lexicon` (with matching `language_family`) to verify realistic `confusable_with` alternative accent hypotheses.\n"
            "4. Never increase confidence above the deterministic `confidence_ceiling` returned by `audit_accent_evidence`.\n"
            "5. If `is_supported_language=false`, enforce `validated_accent='Not Applicable (Unsupported Language)'`.\n"
            "6. Return `approved`, `validated_accent`, `calibrated_confidence`, `conflicting_evidence`, "
            "`alternative_hypotheses`, and `critique_notes` in `final_output`."
        )
