"""User-scoped OpenTelemetry execution trace reader."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "get_traces"
DESCRIPTION = "Inspect recent OpenTelemetry workflow, agent, and tool execution spans for the current authenticated user."


class Input(StrictModel):
    run_id: str | None = Field(default=None, description="Optional run_id to filter spans to a specific workflow execution.")
    limit: int = Field(default=30, ge=1, le=100, description="Maximum number of trace spans to return.")


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    if context.store is None or context.user_id is None:
        raise PermissionError("Authenticated user context is required to inspect traces.")
    spans = context.store.get_traces(user_id=context.user_id, run_id=arguments.run_id, limit=arguments.limit)
    return {"count": len(spans), "spans": spans}
