"""Dynamic Supervisor Orchestrator with deterministic Kahn DAG validation."""

from __future__ import annotations

import json
from typing import Any

from accent_platform.agents.registry import DESCRIPTIONS, descriptions
from accent_platform.contracts import SupervisorPlan


class SupervisorOrchestrator:
    """Uses Gemini 2.5 Flash to plan a dynamic multi-agent DAG, then validates it deterministically."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def create_plan(self, state: Any, conversation_history: list[dict[str, Any]] | None = None) -> SupervisorPlan:
        mode = getattr(state, "analysis_mode", "english_and_hindi")
        prompt = (
            "You are the Supervisor Orchestrator for an enterprise Multi-Agent Accent Detection System.\n"
            f"Active Language Scope (`analysis_mode`): {mode} "
            "('english_and_hindi' classifies BOTH English accents and Hindi regional accents; "
            "'english_only' strictly gates non-English speech).\n\n"
            f"Available Specialist Agents:\n{descriptions()}\n\n"
            f"Conversation History:\n{json.dumps(conversation_history or [], ensure_ascii=False)}\n"
            f"User Request: {state.request}\n"
            f"Explicit Media URL / Sample: {state.media_url or 'None (check user request text for URL)'}\n\n"
            "Dynamic Planning Rules:\n"
            "1. If the user provides a video/audio URL or `sample://` reference for accent analysis, build a multi-wave DAG:\n"
            "   - Wave 1: `media_intake` (validate URL, inspect metadata, extract bounded <=45s speech clip)\n"
            "   - Wave 2: `transcription` (depends_on media_intake: get timestamps & detect English vs Hindi/Hinglish/other)\n"
            "   - Wave 3 (PARALLEL!): `linguistic` (depends_on transcription) AND `accent_classifier` (depends_on media_intake & transcription)\n"
            "   - Wave 4: `critic` (depends_on transcription, linguistic, accent_classifier: audit language gate, cross-language consistency, conflicts, refine confidence, suggest alternatives)\n"
            "   - Wave 5 (optional for full executive reports): `reporting` (depends_on critic)\n"
            "2. If the user asks about execution traces, latency, or Gemini token/cost usage, plan ONLY `observability`.\n"
            "3. If the user asks to save or recall preferences/memory, plan ONLY `memory`.\n"
            "4. If the user asks a follow-up question about a prior analysis already in Conversation History without a new URL, plan minimal agents (`reporting` or `memory`).\n"
            "5. Every `task.id` must be unique snake_case, and `depends_on` must reference only valid earlier task IDs with zero cycles.\n"
            "6. Put the exact media URL AND active `analysis_mode` inside `context` of the relevant tasks."
        )
        plan = self.model.with_structured_output(SupervisorPlan).invoke(prompt)
        if not isinstance(plan, SupervisorPlan):
            plan = SupervisorPlan.model_validate(plan)
        return self._validate(plan)

    @staticmethod
    def _validate(plan: SupervisorPlan) -> SupervisorPlan:
        if not plan.tasks:
            raise ValueError("Supervisor produced an empty task plan.")

        seen_ids: set[str] = set()
        task_map: dict[str, set[str]] = {}
        for task in plan.tasks:
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task ID in SupervisorPlan: '{task.id}'.")
            if task.agent not in DESCRIPTIONS:
                raise ValueError(f"Unregistered specialist agent in plan: '{task.agent}'.")
            seen_ids.add(task.id)
            task_map[task.id] = set(task.depends_on)

        for task in plan.tasks:
            unknown = set(task.depends_on) - seen_ids
            if unknown:
                raise ValueError(f"Task '{task.id}' depends on unknown task ID(s): {sorted(unknown)}.")
            if task.id in task.depends_on:
                raise ValueError(f"Task '{task.id}' cannot depend on itself.")

        resolved: set[str] = set()
        remaining = {tid: set(deps) for tid, deps in task_map.items()}
        while remaining:
            ready = [tid for tid, deps in remaining.items() if deps.issubset(resolved)]
            if not ready:
                raise ValueError(f"Circular dependency detected in SupervisorPlan involving: {sorted(remaining.keys())}.")
            for tid in ready:
                resolved.add(tid)
                del remaining[tid]

        return plan
