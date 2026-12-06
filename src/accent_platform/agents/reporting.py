"""Agent 6: Explainable Reporting Specialist Agent."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "reporting"
    mission = (
        "Consolidate verified evidence from media intake, transcription, linguistic analysis, acoustic classification, "
        "and Critic validation into a structured executive narrative and optionally save user preferences if requested."
    )
    allowed_tools = ["search_memory", "write_memory"]

    def extra_instructions(self) -> str:
        return (
            "1. Only call `search_memory` if checking custom report preferences, and `write_memory` only if explicitly asked.\n"
            "2. Usually finish in 1 step (`complete=true`) directly from `prior_results`.\n"
            "3. Consolidate: detected language & family, validated English or Hindi regional accent (from Critic), "
            "calibrated confidence, acoustic & linguistic evidence with timestamps, alternative hypotheses, conflicts, and caveats."
        )
