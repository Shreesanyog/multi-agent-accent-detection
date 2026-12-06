"""Platform Memory Specialist Agent."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "memory"
    mission = "Retrieve or persist non-sensitive durable user preferences and accent analysis notes."
    allowed_tools = ["search_memory", "write_memory"]
