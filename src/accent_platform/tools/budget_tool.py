"""Live Gemini 2.5 Flash quota and estimated cost inspection tool."""

from __future__ import annotations

from typing import Any

from accent_platform.contracts import StrictModel

NAME = "get_budget_status"
DESCRIPTION = "Inspect current workflow Gemini 2.5 Flash text/audio call counts, audio seconds billed, and estimated USD cost."


class Input(StrictModel):
    pass


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    if context.runtime is None or context.runtime.budget is None:
        return {"available": False}
    return {"available": True, **context.runtime.budget.snapshot()}
