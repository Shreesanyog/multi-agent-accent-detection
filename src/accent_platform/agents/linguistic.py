"""Agent 3: Linguistic Feature Analysis Specialist Agent (English + Hindi)."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "linguistic"
    mission = (
        "Analyze English OR Hindi/Hinglish transcript vocabulary, grammar, regional idioms, discourse markers, "
        "and spelling indicators against the governed English & Hindi accent rubric."
    )
    allowed_tools = [
        "analyze_lexical_markers",
        "search_accent_lexicon",
        "search_memory",
    ]

    def extra_instructions(self) -> str:
        return (
            "1. Read `transcript`, `language_family`, and `is_supported_language` from `prior_results` (`transcription`).\n"
            "2. If `is_supported_language` is false, do NOT invent regional indicators; complete immediately noting the unsupported language.\n"
            "3. For supported languages (`english`, `hindi`, or `hinglish`), call `analyze_lexical_markers` passing "
            "`language_family` AND call `search_accent_lexicon` (filtered to the matching `language_family`, e.g., 'hindi' or 'english') "
            "to map observed phrases to governed accent categories.\n"
            "4. In `final_output`, return `language_family`, `linguistic_accent_signal` (or 'Neutral / Standard' if no strong regional words appear), "
            "`linguistic_confidence`, `indicators` (with exact transcript quotes and timestamps), and `grammar_and_discourse_notes`."
        )
