"""Platform Observability & Cost Diagnostics Specialist Agent."""

from __future__ import annotations

from accent_platform.agents.base import SpecialistAgent


class Agent(SpecialistAgent):
    name = "observability"
    mission = "Inspect OpenTelemetry execution spans and Gemini 2.5 Flash token/cost budget metrics for diagnostics."
    allowed_tools = ["get_traces", "get_budget_status"]
